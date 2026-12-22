# Multilevel landscape axes: execution contract (generation `mlaxes_20261002`)

> **2026-10-02 amendment recorded:** [Final scientific amendment](multilevel_axis_amendment_20261002.md) resolves all four pending design items and governs this contract where they conflict. Implement and certify its affected paths before clearing their production gates. The plan reproduced below is historical verbatim text; “built, certified” in its proposed stage table is an intended deliverable, not proof that those modules exist. Visual β=0 fits can begin after their amended path, driver and evaluation are ready; completing local geographic heads is not a prerequisite for that first fit. Do not restart verified identity/partition preparation.

**2026-10-02 · PLAN APPROVED (user, 11:32). Implementation handed to an Opus 5.5 session at the user's request (11:35); see [session handoff](multilevel_axis_session_handoff_20261002.md). Live state: [CAMPAIGN_STATUS](CAMPAIGN_STATUS.md). No fit has run.**

This file is the approved execution plan, verbatim, followed by the notes needed to complete its reading ledger. It
implements [the specification](multilevel_axis_model_design_20261001.md) as corrected by
[Codex's plan review](multilevel_axis_plan_review_20261002.md). Stages marked "waits" stay unarmed until Codex records
the amended specification. The numbers quoted are planning-session measurements; production receipts replace them.

---

## Approved plan (verbatim)


## Context

Codex's specification (`v2/multilevel_axis_model_design_20261001.md`) is implemented by Claude
(`v2/multilevel_axis_build_handoff_20261001.md`). Nothing of the production model exists yet: the module holds
only the CPU pilot. My first plan proposed to run the specification literally and report its defects with
diagnostics. Codex reviewed that plan (`v2/multilevel_axis_plan_review_20261002.md`, 11:22) and the user returned
it: the engineering is supported, but six scientific corrections must be settled before the affected fits and
gates run, and reporting a limitation does not complete a component. Inventory and implementation preparation
proceed meanwhile.

This revision therefore (1) applies the corrections that the review states precisely, (2) gates every fit and
gate that depends on a correction still to be written into the specification, and (3) runs only the unaffected
preparation now. It changes no accepted output, mask, native geometry or website content and does not touch Biel
work. The specification stays Codex's: I list what the engine needs from each amendment; I do not design them.

## What runs now, and what waits

| | Work | Depends on |
|---|---|---|
| **Now** | Records; core modules; known-answer check; `inventory`; capture-track `partitions`; `moments`; `benchmark`; CPU smoke of every built stage | nothing pending |
| **Built, certified on a smoke generation, not armed** | `development_fit`, `select`, `production_fit`, `calibrate`, `final_test`, `freeze`, `corpus_score`, `place_estimates`, `local_extensions`, `characterize`, `report` | amended contract (below) recorded, its deltas implemented and re-certified |

The queue is armed through `benchmark` only. I report the inventory receipts, the benchmark and the measured ETA,
and then execute the registered sequence once the amended contract exists.

## Corrections applied in this plan (stated precisely by the review)

1. **Axes before calibration.** Patch and scene rotations, score scales and sign conventions are derived from
   training data and frozen at the end of `production_fit`; `calibrate` and `final_test` act on those exact
   outputs; `freeze` only seals provenance and claim status. Every fallback model (the registered comparator of a
   claim) gets its own rotations and calibration before the test is opened, so a failed increment selects a
   predefined, evaluated model, never a recombination.
2. **Population.** All eligible captures carry the primary T and S estimates, the coverage figures and the
   trade-off accounting, with equal capture mass. The verified-sequence stratum restricts only the strongest
   independent-capture claims (G), stated as limited to it. Weaker-identity and source-overlap sensitivities are
   reported separately without a precision claim; creator concentration is a dependence diagnostic.
3. **Coverage denominator.** The capture-weighted, globally centred full-atom variance is the primary denominator;
   the positional-mean contribution is disclosed; cell-centred and token-weighted curves are companions.
4. **Compression is not reproducibility.** The rule-6 clause is reported as a compression measurement beside a
   random family of equal rank; reproducibility evidence is subspace stability and held-out score correspondence,
   stored as continuous measures. Squared cosine > 0.5 and interval overlap are reporting conventions only.
5. **Configuration.** A Q rung is tested against the incumbent rung; Q = 0, parameter-matched and higher-H models
   are the architecture comparisons. The arrangement effect is the predictive gain over the same-capacity model
   with cell positions reassigned, repeated on the registered refits.
6. **Missing-support error model.** Predictors gain the 64 original-cell indicators (regularised) and the
   magnitude of the score, using only what the partial query provides; errors are reported by magnitude,
   footprint and count.
7. **Engineering conditions.** Every solver step is accepted on the directly evaluated objective, not on a
   monotonicity argument; the own-coordinate repair is versioned with raw coordinates and provenance kept; every
   measurement quoted below is re-established by a production receipt.

## Corrections that need an amended specification (affected stages do not run)

| Item | Blocks | What the engine needs written down |
|---|---|---|
| **Local geographic representation** (review §1) | every geographic head, joint geography, place estimates | The logarithmic length ladder; the local or multiresolution approximation for short lengths; the omitted-kernel-energy rule that admits a head; the name and scope of a coarse-only release if the local part is deferred |
| **Fidelity constraint replacing §7 rule 1** (review §2) | selection among joint (α > 0) models | The adopted statement: threshold, denominator, how capacity rises to meet it, what is reported when it cannot be met |
| **Shrinkage separated from geographic evidence weight** (review §3) | the joint objective with geography, head fitting | The amended F with its view-coefficient and head equations and the reliability rule for geographic evidence |
| **Geographic holdout and dependence protocol** (review §7) | block scheme for every interval, geographic track, buffer | Held-out territories and buffer bands; the residual and its cross-fitting; the primary block scheme, frozen before competitive selection; the treatment of sparse-block intervals |

Engineering facts that bound these designs (sample measurements; receipts follow from `inventory` and `partitions`):

- Candidate lengths as registered: 0.6 m, 2.9 m, 35 m (nearest other sequence) and 17, 76, 170 km (random pairs).
  A capture is a median 4.3 km from the nearest of 256 landmarks and 0.18 km from the nearest of the 8,192 pool.
- A head with m features has m × (H + Q) coefficients. Dense solves are practical to m ≈ 2·10⁴; beyond that the
  features must be sparse and the solve iterative. At m = 10⁵–10⁶ (what lengths of a few hundred metres need) a
  head over all H + Q ≈ 2,000 coordinates has 10⁸–10⁹ coefficients, so a local head needs sparse features and a
  reduced or low-rank set of coordinates. Omitted kernel energy is available per capture for any landmark set.
- Profiled weight of a view in the geographic term at Q = 0 is κλ/(1 + κλ): 39× larger for one cell than for 64
  at λ = 0.01. With today's mask counts, views with 1–7 cells are 2.1 % of capture mass and 33 % of the κ-weight.
  The engine takes a separate shrinkage weight and geographic weight per view once the equations are fixed.
- With 40 % of 10-km tiles reserved by hash, about 61 % of fit captures lie farther than 2.5 km from every reserved
  tile, 25 % at 5 km, 2–5 % at 10 km. Occupied blocks: 582 at 10 km (effective 72), 161 at 20 km, 49 at 40 km.
  Any metadata-defined territory scheme can be frozen at `partitions` with its retained mass reported.
- Verified sequence identity covers 8,249,102 captures (82.9 %), all Mapillary; one creator holds 42.3 % of them.

On request I can produce further CPU measurements from the ledgers (representability by length and landmark
count, retained mass under a proposed territory design, weight shares by support band) without any fit.

## Readings kept from the first plan (in the execution contract, open to correction)

- **α** enters at Order step 4 and around the winner; steps 1–3 run on the PCA basis.
- **S task:** per view, cells ranked by a deterministic hash; max(1, ⌊(n + 2)/4⌋) withheld, at least one kept; the
  ridge uses the context count; one-cell views have no task and are counted.
- **Capacity:** rule 6 sets the decisive H from the full-partition PCA ladder on selection data (95 % under the
  primary denominator; the 90 % rung as sensitivity); candidates are compared at that H and its doubling.
- **Identity:** capture = panorama parent or Mapillary image; one canonical row per view, duplicate exports carry no
  mass; dependence group = union of parent, duplicate, census-sequence and sample-pair relations; day × camera
  badge and creator are diagnostics. The 512-photograph panel's whole groups (118,044 captures) go to fit.
- **Coordinates:** own manifest coordinate; census position for the 457,891 pair-second frames of
  `mapillary_sequence` (they carry the first frame's coordinate; median offset 8.8 m, maximum 15.5 m); labelled.
- **Decisive refits** are production-scale, on halves by hash of each group's 10-km block (subject to the
  dependence protocol).
- **Budget:** 12 GPU-hours meter development fits and their evaluations, summed over cards.
- **Test access:** after the claims freeze, each confirmation block is read once (capture-track test, geographic
  challenge, source transfer, language, local extensions).
- **Language:** one ridge-logistic head per (axis, term) with the registered nuisance covariates; captioned views
  follow their capture's split; *caption-supported candidate* = frozen pole term confirmed at FDR 0.05; no name
  is marked photographically reviewed. **CLS** is recorded as unavailable (no registered reviewed population).
- **Stored scores:** every scene coordinate in float16 plus an exact on-demand function.

The complete ledger (these and about thirty smaller points, each with the quoted sentence and the alternative)
goes into `v2/multilevel_axis_implementation_20261002.md`, with the pending items marked, before any fit.

## Code to build

New modules in `graph_pipeline/explanatory_axes/multilevel/` (pilot files stay untouched, they are hash-stamped;
no top-level `explanatory_axes/*.py` is added or edited, which would stale the DINO-axes certificate). Run as
`python -m explanatory_axes.multilevel.cli <stage> --gen mlaxes_20261002` from `graph_pipeline/`.

| Module | Holds |
|---|---|
| `config.py` | Every §3–§12 parameter with its section, resolved readings, pending amendments as explicit unset fields that refuse to run, numerical settings kept apart from contract parameters; `resolved_config.json` with a hash |
| `store.py` | Receipts bound to input / mask / dictionary / split / config / checkpoint / code / environment hashes; `verify`; progress JSON (state, done/total, throughput, elapsed, PID, unit, log, checkpoint, dependency); output lock; test-access guard |
| `archive.py` | Row-subset batches from the flat archive (fp16 bits viewed as float16, logical lengths, mask bits, zero-code tokens kept out of E); pooled view vectors; compact subset archives; identity spot-check against `.global_index.npy` |
| `identity.py` | `inventory`, `partitions` |
| `moments.py` | Capture-weighted μ, μ_c, π_c and float64 Gram matrices per fitting stream; PCA ladders |
| `model.py` | View solve (Schur), sufficient statistics, head / field / basis updates with objective acceptance, rank extension, closed forms, rotations, mask-only diagnostics; per-view shrinkage and geographic weights as separate inputs |
| `geo.py` | Feature interface for geographic heads (dense or sparse), Matérn-3/2 landmarks as the first implementation, omitted-kernel-energy diagnostic, head solves |
| `fit.py`, `evaluate.py` | Trial loop with checkpoints and resume; T, S, G, I per view → capture → group; block bootstrap over any frozen block scheme; position-reassigned control |
| `search.py` | Development ledger (queue, coordinate descent, budget meter); selection rules as functions over saved per-capture losses |
| `production.py`, `calibrate.py`, `final_test.py`, `freeze.py` | The corresponding stages, in the corrected order |
| `score.py`, `place.py`, `local.py`, `naming.py`, `report.py` | Corpus scores; place estimates and atlas refresh; local extensions; language and cards; internal HTML |
| `checks.py`, `benchmark.py`, `cli.py` | Known-answer check; resource benchmark; stage CLI with `verify` and `status` |

Drivers in `scripts/one_off/`: `_gpu_slot.sh`, `_run_mlaxes_20261002_prep.sh`, `_run_mlaxes_20261002_bench.sh`; the
later segment drivers are written with their stages and armed only after the amended contract.

### Reused, not rewritten

- `scripts/one_off/sparse_atom_full_gram.py`: `open_archive`, `read_part` (verified reader), `accumulate` /
  `symmetrize` (GPU scatter Gram; capture weights enter as √w on the values), `gpu_device` (card assertion).
- `scripts/one_off/local_axes_pass.py`: token-chunk passes, per-context accumulators, the 483 registered contexts.
- `scripts/one_off/prepare_landscape_capture_metadata.py` (exact integer id parsing); census
  `outputs/mapillary_offroad_census/census_enriched.parquet` (sequence ids, creators, own coordinates).
- `explanatory_axes/cli.py`: `atomic_json/npz/npy`, `identity`, `sha`, `digest`, `output_lock` (import only).
- `scripts/one_off/_gated_run.sh`; unit conventions of the recent Biel drivers (RC files, `expandable_segments`).
- `field_location_atlas_20261001.py` (`extract`, `page`), `field_neighborhood_reselect_20261001.py` (`balls`,
  `index_tree`), `sparse_atom_direction_photos.py` (cell shading), `graph_pipeline/corpus_tars.py`.
- Language evidence: `concept_atlas/`, `release_terms/`, `external_evidence/`.
- Warm start `…/confidence/production_sparse_atoms_content_r64.npz` (sha e0169467…), orthonormalised, as the
  initial basis of the α > 0 fits at H = 64; reaching the closed-form optimum from it is an engine test.

### How the equations run at this scale (supported by the review, kept)

- **No per-token H-vector in fitting.** Content coefficients are profiled exactly; a view needs its pooled vector
  times W (dense GEMM on densified batches; ≈ 700 distinct atoms per view, 5× fewer than token nonzeros) and
  per-token dots with the per-cell tables W·B_c (Q columns), then the Q × Q Schur system. Mask-dependent matrices
  are contractions of one 64 × 64 × Q × Q tensor, computed per batch for its distinct footprints (2.09 M exist).
- **Sufficient statistics.** J is a polynomial in (W, B, U) whose coefficients are Gram-type matrices plus per-pass
  arrays of size 64 × 32,768 × Q. One data pass re-solves the configuration coefficients; heads, field and basis
  then update with no further pass. A direct token-level evaluation of J is the reference in the check.
- **Updates.** Heads: exact solve. Field B: step on the centred, whitened constraint set. Basis W: polar factor of
  T_α·W + α·N_q (PCA at α = 0). Rank doubling appends leading eigenvectors of the residual operator. Each step is
  accepted only if the evaluated objective does not rise.
- **Closed forms.** With Q = 0 the optimum at any α, ridge and H is an eigenproblem of a blend of Gram matrices:
  content controls, parameter-matched controls and every H rung need no data pass.
- **Evaluation.** S and G use pooled projections and per-token Q-dots; only T needs per-token projections, once per
  distinct basis. Per-capture losses are saved for every trial, so any stratum split, block scheme or gate
  definition is applied afterwards without a model pass. This is what lets the amendments land without refitting.
- float64 for accumulators, the objective, D × D and D × H algebra, Schur and kernel solves; float32 for token
  values and batch GEMMs.

## Stages (corrected order)

| Stage | Does | State in this plan |
|---|---|---|
| inventory | 16,576,564-row ledger (capture, view slot, canonical / duplicate, usable cells, zero codes, raw and own coordinate with provenance, season, sequence, creator, badge, dependence group, identity stratum) with capture and group tables; receipts of archive, mask, dictionary bound; identity spot-check | runs now, CPU < 1 h |
| partitions | Capture track: group hash → fit 70 / selection 10 / calibration 10 / test 10; development sample (65,536 captures); S query cells; footprint inventory; halves. Geographic track and block scheme: frozen in a second step once the protocol is written | capture track now; geographic step waits |
| moments | μ, μ_c, π_c and Gram matrices (fit halves, development sample, selection); subset archives; eigendecompositions; development and production PCA ladders under all three denominators; capture-weighted PCA controls (both centrings) against the national token-weighted PCA | runs when a card is free, GPU ≈ 1.5 h, CPU ≈ 1.5 h |
| benchmark | On the target card: pass and evaluation times, VRAM, RAM for H ∈ {64, 256, 1024, 2048}, reference path = fast path, production-pass projection, storage projection → measured ETA | runs after moments, GPU < 30 min |
| development_fit | Content controls at every rung (closed form) → Q rungs with penalty coordinate descent and the position-reassigned control → H doubling → geographic heads and joint alternatives → challengers → sensitivities; ≤ 12 GPU-hours | waits (geography, fidelity gate, block scheme) |
| select | Amended rules on saved per-capture losses, all eligible captures primary; trade-off frontier T / S / G; provisional winner, failed increments, unsearched capacity, production fit list | waits |
| production_fit | Winner, comparators of live claims, half fits, second initialisation; rules re-checked on selection data; **axes: rotations, scales, signs frozen for the winner and each fallback**; claims freeze | waits |
| calibrate | Missing-support envelope with footprint and magnitude predictors, place predictive variation, model stability, on the frozen axes of the winner and of each fallback | waits |
| final_test | Capture-track test block read once: each claim against its registered comparator; envelope coverage | waits |
| freeze | Seals provenance and claim status of the tested instrument; no new coordinates | waits |
| corpus_score | Visual-only scores of every supported view, capture means and spread, support diagnostics, zero-support ledger; fit coverage and score coverage side by side | waits |
| place_estimates, local_extensions, characterize, report | As specified; geographic and source-transfer work marked pending until its test has run | waits |

## Queue and GPU use

- **Ruling 10:42 (both cards after Biel S1, Biel's S2 / S3 wait until the production fits are done) was given for a
  chain that ran straight into fitting.** Since fitting now waits for the amended contract, the lane takes one
  card only for `moments` and `benchmark` (≈ 2–3 GPU-hours), once that card's S1 arms have written `S1_RC` and it
  has been idle ten minutes, then releases it. Biel is not held up in between. The ruling applies again when the
  fitting sequence is armed. Recorded in DECISIONS and CAMPAIGN_STATUS so the Biel session reads it.
- Launch form: `systemd-run --user --unit mlaxes-20261002-<segment> -p ManagedOOMPreference=avoid --working-directory=… bash scripts/one_off/_run_mlaxes_20261002_<segment>.sh`;
  inside, each stage is `_gpu_slot.sh <card> <name> bash _gated_run.sh <measured GB + headroom> <name> $PY -m explanatory_axes.multilevel.cli <stage> …`.
  Each stage writes an RC file; the next requires RC = 0 and `cli verify <stage>`, never a marker alone.
- `_gpu_slot.sh`: flock on `v2_data/gpu_locks/card<N>.lock`; `card<N>.owner.json` (unit, PID, lane, since);
  `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<N>`.
- Segments now: `prep` (CPU: inventory, capture-track partitions, subset archives; starts at once, threads capped
  beside Biel) and `bench` (on-device check and smoke, moments, benchmark). Later segments (`fit`, `production`,
  `products`, `robustness`) keep the design of the first plan: job-board development ledger over two cards,
  comparators fitted side by side, checkpoint and resume per pass.
- A monitor on RC files, unit state and failure signatures is armed in the same turn as each launch; results are
  reported in chat when they land.

## Storage

| Store | Size (projected; measured at inventory / benchmark) | Place |
|---|---|---|
| Receipts, progress, ledgers, configs, tables, report | small | `graph_pipeline/outputs_v2_vitl_multilevel_axes_20261002/` (ext4) |
| Development + selection subset archives and Gram matrices | ≈ 42 GB | `/media/jubooz/DISK_2/v2_multilevel_axes_20261002/` (ext4 NVMe) |
| Fit-half Gram matrices, checkpoints, per-trial losses | ≈ 17 GB + ≈ 25 GB | `/` under the generation directory, capped |
| Corpus score shards (float16), calibration / test tables, archived Gram matrices | 70–140 GB | `/media/jubooz/Data_1/v2_multilevel_axes_20261002/` (exFAT: few large files, no symlinks, receipts on ext4) |

Every stage checks projected bytes against free space with a reserve before it starts and refuses otherwise.

## Verification

- **Known-answer check** (`cli check`, CPU and then the target card): row / cell identity across shard boundaries;
  fp16 bit view; sparse loss = dense loss; support normalisation; capture mass (a duplicated export adds none);
  token-order invariance with attached positions and sensitivity without them; masked-cell invariance; kernel
  whitening, centring and omitted energy; zero-geography inference; a planted held-out leak is refused; Schur =
  dense solve; fast statistics = reference statistics = direct J; no accepted step raises J; closed forms reached;
  rotations preserve reconstructed values and covariance; mask-only diagnostics = dense; resume reproduces state.
- **Smoke generation** `mlaxes_smoke` (2,000 hash-drawn captures, tiny ranks): every built stage end to end on CPU,
  then on the target card as the first step of a GPU segment. Pending amendments run in smoke only behind an
  explicit placeholder flag that production configuration refuses.
- **Health gates:** each launch is confirmed through its first heavy stage and first checkpoint; after any crash,
  products are counted and opened against their manifests before a resume.
- **Evaluation guards:** untrained, constant and permuted-position controls are scored before any metric is read;
  only `final_test` and the later confirmation blocks may open test rows, each once, after the claims freeze.

## Records

- `v2/DECISIONS.md`: today's directive (09:56), the GPU ruling (10:42), the return of the plan with the review's
  findings (11:25) and plan approval. The review's recommendations are recorded as such, not as rulings beyond
  what the user stated.
- `v2/multilevel_axis_implementation_20261002.md`: execution contract cited by the code (reading ledger, applied
  corrections, pending amendments, numerical settings, resume commands).
- `v2/CAMPAIGN_STATUS.md`: the lane paragraph replaced at every state change, including which stages are armed and
  which wait on the amended contract. `v2/README.md`: the plain "where we are" paragraph.
- `v2/RESULTS.md`: only measured, accepted results with provenance (inventory counts, benchmark, later stages).
- `results_1_audit.md`: the `mapillary_sequence` pair-coordinate defect, once the inventory has counted it.
- `v2/FUTURE_WORK.md`: CLS branch pending a registered reviewed population; human photographic review; a later
  full-data descriptive refit; regionalisation / graph generation comparison.
- Nothing is committed unless asked.

## Order of work and what is reported when

1. Records, core modules, known-answer check on CPU; `prep` launched: capture, group, stratum and partition counts
   by source, the coordinate-repair count and the support-band weight shares reported with receipts.
2. Remaining stage code built against the smoke generation while `bench` waits for a card: Gram and PCA-ladder
   results (coverage under each denominator), benchmark throughput, peak RAM / VRAM, storage, measured ETA.
3. When the amended contract is recorded: its deltas implemented, the check and smoke re-run, the geographic
   partition frozen, then `fit` → `production` → `products` / `robustness` armed and reported as in the first plan
   (selection outcome with unsupported increments, claims freeze, final test, scoring coverage, report, names
   with review status, atlas refresh).

---

## Reading ledger: sources and supersessions (to be consolidated here before any fit)

The detailed readings came from two independent sub-agent reviews of the specification, saved verbatim in
`graph_pipeline/explanatory_axes/multilevel/design_notes_20261002/`:

- `solver_engine_review.md`: algebra audit (items I1–I15); statistics set A (fixed coefficients, reference) and set B
  (content profiled, fast); head / field / basis updates; closed forms K1–K5; mask-only diagnostics; the invariants
  of the known-answer check with their synthetic constructions.
- `identity_partition_selection_design.md`: capture keys, view slots, dependence groups, ledger columns, hashing,
  partitions, metric estimators, block bootstrap, trial queue, calibration, naming, local extensions, and 38
  numbered ambiguities, each with a recommended reading and its alternative.
- `data_contracts.md`, `module_and_pilot_map.md`, `queue_and_machine_state.md`: exploration reports (reader APIs,
  archive / mask / dictionary receipts, manifest schema, pilot code, launch conventions; the live machine state in
  the last one is from 10:00 and stale).

Before any fit, the executing session copies every reading it adopts into this section (quoted sentence, reading,
alternative). Where the notes differ from the approved plan or from Codex's review, this table governs:

| Topic | In the notes | Governs |
|---|---|---|
| Deciding population | verified-sequence stratum decides every rule (design note §5.6, §11.1) | all eligible captures are primary for T, S, coverage and trade-offs; the verified stratum limits only the strongest independent-capture G claims (review §5) |
| Coverage denominator | strictest cell-centred retention (solver I2) | capture-weighted, globally centred full-atom variance is primary; cell-centred and token-weighted curves are companions (review §6); H still read from the full-partition PCA ladder |
| Rotations and calibration | axes, signs and order frozen at F2 before the test, but the primary model settled after it by removing failed increments (design note §7); the first plan built the §8 rotations at `freeze`, after calibration and the test (review §4) | rotations, scales and signs frozen at the end of `production_fit` for the winner and for each fallback; calibration and tests act on them; `freeze` seals (review §4) |
| Missing-support predictors | four predictors (design note §6.1) | plus the 64 original-cell indicators, regularised, and the score magnitude (review §8) |
| Rule-6 clause | "satisfied by construction" | a compression measurement beside a random family of equal rank; reproducibility = subspace stability and held-out score correspondence, kept continuous (review §6) |
| Stability thresholds | squared cosine > 0.5, interval overlap (design note §6.3) | reporting conventions only; continuous measures stored |
| Arrangement effect | S gain of a Q rung | gain over the same-capacity model with cell positions reassigned, on the registered refits (review §6) |
| T gate (§7 rule 1) | paired one-standard-error envelope (design note §5.6; solver I1) | **pending** fidelity constraint; no decision is coded; ΔT and the T / S / G frontier are saved per trial |
| Block side, buffer, degenerate bootstrap, re-entry | 10 km then max(10 km, 2 × buffer), one re-entry (design note §2.3, §4.2–4.3; solver I6) | **pending** dependence protocol; the bootstrap runs over any frozen block scheme, no decision until it is recorded |
| Geographic track | hashed 10-km tiles, 20 % / 20 % (design note §2.2) | **pending**; territories and buffer bands to be specified |
| Geographic heads, κ in the head term, landmarks, screening on frozen coefficients | solver §2.1–2.2 head parts, I5, I12; design note B4 | **pending** amended objective and local representation; the engine exposes separate per-view shrinkage and geographic weights and a dense-or-sparse feature interface |
| Capture coordinate | own manifest coordinate, else pair anchor; census as diagnostic (design note §1.3) | census position for pair-second frames where matched, labelled, raw coordinate kept (plan; review: versioned repair with provenance) |
| Solver acceptance | steps monotone by construction, with no rejection (solver I11, §2.2) | every step accepted only if the directly evaluated objective does not rise (review) |

**Open point, decided: the canonical row among duplicate exports (R02).** Adopted reading,
`READINGS['R02_canonical_export']` = `lowest_global_index_among_supported_else_lowest`: within a capture, the canonical
row of a view slot is the lowest `global_index` among its supported exports, or the lowest `global_index` when no export
is supported. The inventory reports the count of view slots where the choice matters (slots whose lowest-index export
is unsupported while another export is supported). Alternative: the design note's lowest `global_index` whatever its
support (design note §1.2, §11.18 R; the note listed the support-aware choice as its alternative). Reason: spec §3
says "Duplicate exports, extra caption crops and alternate renderings supply no extra population mass." and "Keep
zero-support views/captures in the ledger without fabricating scores." Duplicate exports are not always copies:
8,606 `mapillary_sequence` frames have exports with differing mask bits (design note §0). Choosing an unsupported
export when a supported rendering of the same view exists would discard observed support. Under either rule a
duplicate export carries no mass.

Not independently reproduced by Codex and to be re-established by receipts: the national inventory counts, the
coordinate-repair count, the landmark and length measurements, the support-band weight shares, every runtime and
storage estimate.

### Adopted readings

One entry per id of `config.READINGS` (`graph_pipeline/explanatory_axes/multilevel/config.py`), in id order; R40, R44
and R45 are not used; R61 to R66 were added on 2026-10-02 during the core build and its review. R67 to R77 record the amendment of 2026-10-02, which also replaces R29 to R32. The reading column states the config value in words, with config names in code font. Status:
**adopted** (used in production), **provisional** (used now, revisable by the named `config.PENDING` item), **pending**
(no production value; the named item governs and only the smoke runs its placeholder). Sources: spec =
`v2/multilevel_axis_model_design_20261001.md`; review = `v2/multilevel_axis_plan_review_20261002.md`; contract = the
approved plan above; design note = `design_notes_20261002/identity_partition_selection_design.md` (§11.n R is its
reading n, A its alternative); solver = `design_notes_20261002/solver_engine_review.md`. Quotes are verbatim, with the
source's own markup; " · " separates two quotes. Each receipt binds, by value, the readings and parameters its
stage uses (`config.STAGE_BINDINGS`; later stages bind all of them).

| Id | Quoted text (source) | Adopted reading (config value) | Alternative | Status |
|---|---|---|---|---|
| `R01_capture_key` | spec §3: "A recorded capture is one original acquisition." · spec §3: "Unknown parent identities use a separately labelled image-level fallback." | Capture key by source: google `google:{pano_id}`; apple `apple:{pano_id}`; mapillary_pano and mapillary_pano_ch `mapillary:{pano_id}`; mapillary_sequence and mapillary_expansion `mapillary:{mapillary_image_id}`; flickr `flickr:{pano_id}`; commons `commons:{pano_id}`. Ids are parsed exactly as integers where numeric, never via float. | A separate namespace per manifest source (not given in the notes; the ledger's own contrast). Today's manifest has no cross-cohort overlap (design note §0), so no current count depends on the choice. | adopted |
| `R02_canonical_export` | spec §3: "Duplicate exports, extra caption crops and alternate renderings supply no extra population mass." · spec §3: "Keep zero-support views/captures in the ledger without fabricating scores." | Lowest `global_index` among the supported exports of a view slot, else the lowest `global_index`. The inventory reports the count of view slots where the choice matters. | Lowest `global_index` whatever its support (design note §1.2, §11.18 R). Decided above. | adopted |
| `R03_view_slot` | spec §3: "Canonical views of one panorama share its mass; an original ordinary photo or video frame is one capture." · spec §5: "first score individual canonical views; the recorded-capture mean is their equal-weight average." | View slot by source: panoramas, `{suffix}` and `{image_type}` joined by a vertical bar; mapillary_sequence and mapillary_expansion `frame`; flickr and commons `image`. | Every manifest row its own view, which would give duplicate exports view mass (not given in the notes; the ledger's own contrast). | adopted |
| `R04_dependence_group` | spec §3: "A sequence is a dependence group, not one capture." · contract, Readings kept: "dependence group = union of parent, duplicate, census-sequence and sample-pair relations; day × camera badge and creator are diagnostics." | Union-find over parent, duplicate, census-sequence and sample-pair relations. The day × camera badge and the creator are diagnostics only. | Without the sample-pair edge, 69,583 pairs split (design note §11.17 A). With the badge in the union, Apple would merge every vehicle nationwide on a given day (design note §1.5). | adopted |
| `R05_identity_strata` | spec §6: "The primary result uses verified independent groups; weaker-identity results are a separate stratum, not discarded corpus observations." · contract, Corrections applied 2: "The verified-sequence stratum restricts only the strongest independent-capture claims (G), stated as limited to it." | Four strata: `verified_sequence`, `pair_only`, `parent_only`, `image_fallback`. Strata never redefine the population: all eligible captures are primary for T, S, coverage and trade-offs; the verified stratum limits only the strongest independent-capture G claims. | Every decision on the verified stratum, which is Mapillary only (design note §5.6, §11.1 R). Superseded by review §5. | adopted |
| `R06_support` | spec §3: "Support affects the coefficient regularization and diagnostics below; it never supplies a new population exclusion threshold." · spec §6: "For S, views with fewer than two usable cells have no context/query task; report their weight separately and still include them in T and corpus scoring." | Usable cell = retained and nonzero code. The S task needs at least 2 cells. Low-support views (1–7 cells) are ordinary supported views. | A minimum cell count such as the legacy eight-cell eligibility, which would drop 224,143 supported rows with 1–7 cells (design note §0). | adopted |
| `R07_coordinate` | contract, Readings kept: "own manifest coordinate; census position for the 457,891 pair-second frames of `mapillary_sequence` (they carry the first frame's coordinate; median offset 8.8 m, maximum 15.5 m); labelled." · contract, Corrections applied 7: "the own-coordinate repair is versioned with raw coordinates and provenance kept" | Order: own manifest coordinate, then census position, then pair anchor. Repair version `coordfix_v1`. The census position serves `mapillary_sequence` pair-second frames without an own-coordinate export. The raw manifest coordinate is kept beside the repaired one. | Own manifest coordinate, else the pair anchor (frame A's coordinate, up to 15.5 m off); census only as a diagnostic (design note §1.3, §11.18 R). | adopted |
| `R08_capture_track` | spec §6: "deterministic hash of the union of verified parent/duplicate/sequence relations assigns groups to 70% fit, 10% selection, 10% calibration and 10% final test." · spec §6: "All canonical views follow their capture." | Hash purpose `capture-track` on `group_key`. Whole groups of the panel are development-only and forced to fit. | A re-draw that hits the shares exactly. The design note reports realised shares and does not re-draw (§2.1). | adopted |
| `R09_dev_sample` | spec §7: "Development comparisons begin on a deterministic uniform sample of 65,536 training captures, retaining all their usable canonical views/cells." · spec §3: "Sampling must use uniform captures or exact inclusion-probability corrections." | Hash purpose `dev-sample` on `capture_key`, over supported fit captures. Prefixes of one hash order are nested samples. | A draw of whole dependence groups: a cluster sample, whose capture count varies with the sizes of the groups drawn (not given in the notes; the ledger's own contrast). | adopted |
| `R10_S_task` | spec §6: "Withhold 25% of admitted nonzero cells by deterministic hash" · contract, Readings kept: "per view, cells ranked by a deterministic hash; max(1, ⌊(n + 2)/4⌋) withheld, at least one kept; the ridge uses the context count; one-cell views have no task and are counted." | Withheld: max(1, ⌊(n + 2)/4⌋) cells (`max(1,(n+2)//4)`), at least one kept, at least 2 cells for a task. Order: splitmix64 hash rank per view. Robustness set: nested prefix of the same order, 50 %, capped at n − 1. | Independent per-cell thinning, which leaves a two-cell view with no task 62.5 % of the time (design note §3, §11.9 A). Or k = clip(round(n/4), 1, n − 1) (solver I7). | adopted |
| `R11_capacity_rung` | spec §7 rule 6: "Continue until held-out T retention reaches 95% of full atom variance or the numerical budget is reached; do not require a new pair of full model refits at every rank rung." · contract, Readings kept: "rule 6 sets the decisive H from the full-partition PCA ladder on selection data (95 % under the primary denominator; the 90 % rung as sensitivity); candidates are compared at that H and its doubling." | The smallest H on the full-fit PCA ladder whose selection retention reaches the fidelity target (`CONTRACT['fidelity_target']` 0.95; `fidelity_sensitivity` 0.90). Candidates are compared at that H and its doubling. | The development-stream ladder (design note §11.8 A). | adopted |
| `R12_coverage_denominator` | contract, Corrections applied 3: "The capture-weighted, globally centred full-atom variance is the primary denominator; the positional-mean contribution is disclosed; cell-centred and token-weighted curves are companions." | `capture_weighted_global_centred`: A_sel‖x − μ_train‖² is primary. The positional-mean share is disclosed. Cell-centred and token-weighted curves are companions (review §6). | The cell-centred (μ_c-centred) denominator D3 = A_sel‖x − μ_c,train‖² (design note §11.8 A; solver I2, which calls it the strictest), or the raw D4 = A_sel‖x‖² ≈ 1 (solver I2). The adopted denominator is solver I2's D2. Superseded by review §6. | adopted |
| `R13_alpha_role` | spec §7: "(4) select geographic heads cheaply on frozen visual coefficients, then fit joint α alternatives;" | α enters at Order step 4 and around the winner. Steps 1–3 run on the PCA basis (α = 0). | α as a coordinate in every cell, at 15 to 150 GPU-hours (design note §5.1, §11.3 A). | adopted |
| `R14_halves` | spec §5: "Two decisive refits on spatial/dependence halves, plus a second initialization of the winning model, measure loading/subspace and held-out score stability." · contract, Readings kept: "production-scale, on halves by hash of each group's 10-km block (subject to the dependence protocol)." | Hash purpose `half` on the 10-km block of the group's coordinate median. | Checkerboard parity (design note §11.14 A). The legacy `contexts/half.npy` is not reused (design note §2.4). | provisional: `geographic_holdout_dependence` |
| `R15_budget_meter` | spec §7: "Set the first comparison batch to a recorded 12 GPU-hour compute budget; finish/checkpoint an active fit at the boundary and report any unsearched capacities." · contract, Readings kept: "12 GPU-hours meter development fits and their evaluations, summed over cards." | GPU-seconds of development fits and their evaluations, summed over cards. | A meter that also charges inventory, moments and benchmark (the design note excludes them, §5.5), or wall-clock hours of the batch (not given in the notes; the ledger's own contrast). | adopted |
| `R16_test_access` | spec §7: "Selection effects invalidate nominal discovery p-values from this search; only the frozen winner versus its registered comparator is tested once on final tests." · contract, Readings kept: "after the claims freeze, each confirmation block is read once (capture-track test, geographic challenge, source transfer, language, local extensions)." | Five confirmation blocks: `capture_track_test`, `geographic_challenge`, `source_transfer`, `language`, `local_extensions`. Each is read once after the claims freeze. | One read of all test data, which holds the core result hostage to the later blocks (design note §11.28 A). | adopted |
| `R17_language` | spec §10: "On the training/selection captioned subset, estimate each term's association with continuous visual-only axis scores using ridge logistic regression with source, season, caption campaign and observed-support covariates; retain explicit missing categories." | One ridge-logistic head per (axis, term) with the registered nuisance covariates. A caption-supported candidate is a frozen pole term confirmed at FDR 0.05. No name is ever marked photographically reviewed. | Per-term heads over all axes, with 1,000 resamples only (design note §11.29 A). | adopted |
| `R18_stored_scores` | spec §11: "Retain efficient on-demand patch scores, not a dense billion-token latent cache." · contract, Readings kept: "every scene coordinate in float16 plus an exact on-demand function." | Float16 scene coordinates plus an exact on-demand function. | Float32 storage: 133 GB for 16.1 M views × 2,064 coordinates (solver I15). | adopted |
| `R19_axes_before_calibration` | review §4: "derive and freeze the training-only patch/scene rotations, score scales and sign conventions before calibration." · contract, Corrections applied 1: "Every fallback model (the registered comparator of a claim) gets its own rotations and calibration before the test is opened, so a failed increment selects a predefined, evaluated model, never a recombination." | Rotations, scales and signs are frozen at the end of `production_fit` for the winner and each fallback. `calibrate` and `final_test` act on them; `freeze` seals (review §4). | The first plan: per-axis calibration before the §8 rotations, which it built at `freeze`, after the test (review §4: "The plan places per-axis calibration before the §8 rotations at `freeze`."). The design note froze "axes, signs and order" at F2, before any test read, but settled the primary model after the test, at F3: "The primary model is the winner with failed increments removed by the fallback column." (design note §7). Superseded by review §4. | adopted |
| `R20_missing_support_predictors` | spec §5: "Predictors are retained fraction, log condition number of the regularized solve matrix, leverage per coefficient and observed loading energy." · review §8: "include the actual 64-cell footprint (regularized original-cell indicators, not coarse bins) and the magnitude of the score being calibrated, using only information available on the partial query." | Six predictors: retained fraction, log condition number, axis leverage, axis observed energy, the 64 cell indicators (regularised) and the absolute score (`retained_fraction`, `log_condition`, `axis_leverage`, `axis_observed_energy`, `cell_indicators_64_regularised`, `abs_score`). | The four spec predictors only (design note §6.1). At Q = 0 they cannot tell equal-size masks apart (review §8; solver I10). | adopted |
| `R21_rule6_clause` | spec §7 rule 6: "At the decisive final capacity, a reproducible added family requires positive held-out compression gain in each of the two training-half fits after span alignment." · contract, Corrections applied 4: "The rule-6 clause is reported as a compression measurement beside a random family of equal rank; reproducibility evidence is subspace stability and held-out score correspondence, stored as continuous measures." | A compression measurement beside a random family of equal rank. Reproducibility = subspace stability and held-out score correspondence, kept continuous (review §6). | The literal gate recorded as satisfied by construction (design note §11.7 R), or a designer threshold (§11.7 A). Superseded by review §6. | adopted |
| `R22_stability_conventions` | spec §8: "If eigenvalues overlap within block-bootstrap uncertainty and individual directions rotate across refits, report a stable family/subspace, not a uniquely determined axis." · contract, Corrections applied 4: "Squared cosine > 0.5 and interval overlap are reporting conventions only." | Squared cosine > 0.5 and interval overlap are reporting conventions. Continuous measures are stored. | The same thresholds as a stability criterion (design note §6.3, §11.25 R), or a designer threshold (§11.25 A). | adopted |
| `R23_arrangement_effect` | spec §7 rule 3: "its arrangement effect repeats in the two decisive refits." · contract, Corrections applied 5: "The arrangement effect is the predictive gain over the same-capacity model with cell positions reassigned, repeated on the registered refits." | The gain over the same-capacity model with cell positions reassigned, on the registered refits. | The S gain of a Q rung alone (supersession table above; solver I3). | adopted |
| `R24_Q_rung_test` | spec §7 rule 7: "Q growth stops after two consecutive rungs fail the supported-increment rule, or its computational boundary." · contract, Corrections applied 5: "A Q rung is tested against the incumbent rung; Q = 0, parameter-matched and higher-H models are the architecture comparisons." | Each Q rung is tested against the incumbent rung. Q = 0, the parameter-matched H + ⌈HQ/512⌉ and higher-H models are architecture comparisons. | Each rung against Q = 0, which never stops once any Q helps (design note §11.5 A; solver I3). | adopted |
| `R25_step_acceptance` | spec §4.2: "W and B update against the stated J, followed by their constrained retractions; reject a line-search step that increases J." · contract, Corrections applied 7: "Every solver step is accepted on the directly evaluated objective, not on a monotonicity argument" | Every solver step is accepted only if the directly evaluated objective does not rise. | Steps taken as monotone by construction, with no rejection (solver I11: "solve the constrained B-subproblem directly (Part 2.1), which is monotone with no rejection."; solver §2.2). Solver §2.0 does check the inner steps: "accepting each only if J decreases, which holds up to roundoff." Superseded; review, Engineering choices: "keep the full-objective acceptance check." | adopted |
| `R26_convergence_report` | spec §7: "convergence: relative J improvement <10^-5 for 3 complete passes;" | The registered stall test plus stationarity residuals for W and B. | The stall test alone. On a toy problem, block alternation stayed 10⁻⁴ to 5·10⁻⁴ above the closed-form optimum after 30 passes (solver I14). | adopted |
| `R27_mask_matrices` | spec §4.2: "Cache mask-specific matrices by the complete support bitset." | Deduplicated per batch and computed on the fly. Results are identical; full caching is infeasible. | A full cache by bitset: 547 GB at H = 2,048 and Q = 16, with 78 % of masks used once (solver I13). | adopted |
| `R28_B_update` | spec §4.1: "QR/whitening must transform coefficients and geographic heads consistently; rank-deficient proposed columns are dropped with a receipt, not padded with numerical noise." | A majorise-minimise step on the centred, whitened constraint set, accepted on the evaluated objective. | A least-squares update followed by a QR/whitening retraction and line search. The retraction preserves predictions, not J (solver I11). | adopted |
| `R29_T_gate` | spec §7 rule 1: "Define T-compatible candidates as those whose T is no more than **one paired block standard error** above the lowest T at the same H." · amendment §3: "No one-SE T envelope remains." | Replaced by the fidelity rule of amendment §3 (R67). ΔT in absolute units and as a share of D_eval, and the T / S / G frontier, are saved for every trial whatever the rule. | The paired one-standard-error envelope of the specification (superseded by the amendment; it was the smoke placeholder until 15:50). | amended: design recorded, certification pending (`fidelity_constraint`) |
| `R30_block_scheme` | amendment §4.2: "Freeze `b` as that largest range, and `B=max(10 km,2b)` before architecture/ridge/head selection." | Replaced by the training-only dependence pilot and the block rule of amendment §4.2–4.3 (R73, R74). | The 10-km provisional side with one re-entry of the design note (superseded). | amended: design recorded, certification pending (`geographic_holdout_dependence`) |
| `R31_geographic_track` | amendment §4.4: "Replace the randomly scattered validation/test tiles with **five contiguous coordinate territories**." | Replaced by five contiguous territories with hashed roles (R75); the geographic transfer is a separate fitting and selection experiment after the first capture-track instrument. | Hashed 10-km tiles, 20 % validation and 20 % challenge (superseded; measured for the record in RESULTS). | amended: design recorded, certification pending (`geographic_holdout_dependence`) |
| `R32_geographic_heads` | amendment §1.1: "The geographic data weight is exactly `ω_i δ_i`." | Replaced by the amended objective and the local representation (R68, R70, R71, R72): geography predicts the observed token field with weight ω_i δ_i; heads are fitted jointly by a matrix-free normal equation. | The κ-profiled head term and Nyström features on 256 national landmarks of the specification (superseded; RESULTS holds the measured representability). | amended: design recorded, certification pending (`local_geographic_representation` and `shrinkage_vs_geographic_weight`) |
| `R33_two_pcas` | spec §2: "Refit a matched weighted PCA control; do not attribute a change caused by weighting to multilevel architecture." · spec §4.2: "For `α=0`, W is capture-weighted token PCA; fit F conditionally afterwards." | Two PCAs from one weighted Gram, labelled: cell-centred S (the α = 0 basis) and globally centred S_tot (the matched control of the national PCA). | One PCA for both roles. The two differ by centring (solver a2, I8). | adopted |
| `R34_ridge_zero_content` | spec §7: "Ridge zero is tested for the pure content/PCA scoring control with a pseudoinverse and explicit unidentified coordinates." | The pseudoinverse equals the identity for pure content. The unidentified list is empty by construction. | No reading changes a number: M_i = I_H for every view with at least one cell (solver I9). | adopted |
| `R35_rule2_scope` | spec §7 rule 2: "Apply the one-standard-error rule: among models within one paired block standard error of the minimum S, choose the fewest fitted decoder/field/head parameters; break ties with lower Q, fewer geographic heads, lower α, then the resolved configuration hash." · spec §7 rule 6: "H growth serves **representation coverage**, not just S." | Rule 2 applies only among H ≥ H_dec. | Rule 2 across all H, which would undo H growth (design note §11.6 A; solver I4). | adopted |
| `R36_adequate_Q0_control` | spec §7 rule 3: "A **configuration increment** is called supported only if its paired 95% interval for S improvement over the adequately capacitated Q=0 control is above zero and its arrangement effect repeats in the two decisive refits." | The lower-S of (H, 0) and (2H, 0), with the same α and head class. The parameter-matched H′ is reported. | Same H only (design note §11.4 A). | adopted |
| `R37_penalty_search` | spec §7: "Search penalties by coordinate descent from `λ_a=λ_q=.01`, `λ_B=.01`; optimize a complete coordinate once, then repeat one full cycle." · spec §7: "If a best penalty remains at an edge, extend that edge by a factor of ten once; a continuing edge is reported unresolved." | In every visited α = 0 cell, starting from 0.01; two cycles; one ×10 edge extension after cycle 2. | A search per α (design note §11.20 A), or an edge extension after each sweep (§11.22 A). | adopted |
| `R38_interpolation` | spec §7: "One factor-of-two interpolation around the winning α/Q/penalty neighborhood is the final numerical sensitivity, not open-ended optimization." | One-at-a-time factor-of-two perturbations, report-only. | Adopt the best perturbed point (design note §11.21 A). | adopted |
| `R39_calibration_regression` | spec §5: "leverage per coefficient" · spec §5: "The 90% level is a declared reporting convention; also tabulate empirical 50/80/95% coverage." | One regression per axis. Leverage is the diagonal in axis coordinates. The procedure is rerun at each coverage level. | A pooled regression with leverage as trace/(H + Q), evaluating only the 90 % envelope (design note §11.23 A). | adopted |
| `R41_metric_I` | spec §6, metric table, row I: "Compare independent capture scores and out-of-support geographic scores" | Reported, never a gate. | Gate geographic transfer on I (design note §11.26 A). | adopted |
| `R42_read_once` | spec §7: "If it fails, report the failure and retain the simpler frozen comparator; do not tune on that test." | Confirmation blocks under the claims-freeze hash, each read once. | A single read of all blocks (design note §11.28 A). | adopted |
| `R43_local_pca` | spec §10: "First fit local PCA to **full-atom residuals outside W**, capture-weighted within context, with training-only loadings." · spec §10: "Use ranks 1,2,4,... and the same held-out gain/stability rules, comparing each local addition to both the frozen global model and its next global-capacity rung." | Uncentred capture-weighted PCA of residuals outside W. Matched-rank global comparator. m = 966 tests (483 contexts × 2 routes). | Centred with a local mean; the full next global rung, which is nearly unreachable; m = tests conducted (design note §11.31 A). | adopted |
| `R46_cls` | spec §9: "Restrict its first comparison to the existing reviewed wholly admissible population with exact identity-aligned CLS." · spec §9: "If reviewed intact support is inadequate, this branch is unavailable; it does not delay the main model." | Unavailable: no registered reviewed wholly admissible population. | Treat the captioned intact views as reviewed, which changes a scientific gate (design note §11.34 A). | adopted |
| `R47_production_stopping` | spec §11: "Fit the selected configuration on the full **training partition** stream, using selection data for the already frozen stopping rule, then evaluate once on untouched calibration/test partitions." | Rules 3, 4 and 6 are re-applied to the production fits on selection data before the claims freeze. | Convergence monitoring only (design note §11.35 A). | adopted |
| `R48_second_initialisation` | spec §7: "Repeat only the winner and comparator that change the conclusion." | The winner always; comparators of live claims within the budget. | Every comparator of a live claim always (the design note gives no alternative, §11.36). | adopted |
| `R49_legacy_split` | spec §6: "Backbone and dictionary reuse makes all new tests **conditional on those frozen representations**, not unseen end-to-end validation." · design note §11.37: "The manifest `spatial_split` and the dictionary's training population are not addressed." | The manifest `spatial_split` is carried as a diagnostic. | Evaluate only outside the dictionary's training population (the design note gives no alternative). | adopted |
| `R50_other_panels` | spec §6: "The old 512-photo panel and all related known parents/duplicates are development-only." · design note §11.38: "The 80-photo audit and the atlas photographs are not named in the spec." | The 80-photo audit and the atlas photographs are not forced to development; they are listed. | Force them to development as well (the design note gives no alternative). | adopted |
| `R51_hashing` | spec §6: "Freeze hashes and identities before any new fit." | H(purpose, key) = the first 8 bytes of sha256 of NS, purpose and key joined by vertical bars, read as a big-endian uint64; u = H / 2⁶⁴. Per-cell and per-resample draws: splitmix64(salt XOR counter) with salt = H(purpose, ""). NS = `mlaxes_20261002`, shared by the smoke. | A library random generator such as numpy's, whose draws depend on platform and library version (design note §1.9). | adopted |
| `R52_S_kappa` | spec §5: "use the exact coefficient equation above with `f=0`, frozen W/B/means/Λ, and the query's retained tokens only." | κ = 64 divided by the number of context cells. | 64 divided by the view's full usable cell count, the κ_i of §4.2 (design note §11.10 A). | adopted |
| `R53_group_key` | design note §1.9: "Component identity is independent of the algorithm: `group_key = "g:" + min(capture_key in component)`." | "g:" followed by the smallest `capture_key` in the component. | An algorithm-dependent label such as a union-find root, which can change with traversal order and move groups between partitions (design note §1.9 states the adopted property; no alternative is given). | adopted |
| `R54_zero_code` | spec §3: "Retained zero-code vectors are recorded separately: their normalized direction is undefined, so they provide no directional atom observation." · spec §3: "Record their support fraction and original magnitude; do not call them masked or quietly erase them from accounting." | Excluded from usable cells; counted with their original magnitude. None exist today; the inventory re-checks (design note §1.7). | Count them as masked cells, which the specification forbids (not given in the notes; the ledger's own contrast). | adopted |
| `R55_missing_coordinates` | spec §4.3: "Captures with missing coordinates keep their visual loss and use f=0; do not impute a locality." | f = 0 with the loss term present. None occur in the current data: all 16,576,564 rows have finite LV95 coordinates (solver, measured facts). | Drop such captures from geographic fitting and evaluation (not given in the notes; the ledger's own contrast). | adopted |
| `R56_sample_pair_edge` | design note §1.4: "This counts as a verified sequence relation because all 388,228 testable pairs agree with the census; it is the only link for the 69,583 unmatched pairs." | Counts as a verified sequence relation. | Omit it, which splits 69,583 pairs (design note §11.17 A). | adopted |
| `R57_badge_creator` | spec §6: "Unknown sequence identity weakens the claim and is reported separately." · review §5: "The plan's creator concentration is an important dependence/transfer diagnostic, not a reason to silently change population mass." | Diagnostics only. | Badge or creator in the union. The design note finds no alternative consistent with the text (§11.16); one creator holds 42.3 % of matched captures. | adopted |
| `R58_panel_groups` | spec §6: "The old 512-photo panel and all related known parents/duplicates are development-only." · contract, Readings kept: "The 512-photograph panel's whole groups (118,044 captures) go to fit." | Whole dependence groups of the 512 panel photographs: development-only, forced to fit. | The panel captures only, or exclusion from fit as well (design note §11.15 A). | adopted |
| `R59_repeats` | spec §7 rule 3: "its arrangement effect repeats in the two decisive refits." | A positive point estimate in both halves. | An interval above zero in both halves (design note §11.14 A). | provisional: no `config.PENDING` item is named; it is read on the R14 halves |
| `R60_residual_operator` | spec §4.2: "Extend W using leading directions of its full-atom residual operator; all 32,768 coordinates remain eligible." | P⊥ S P⊥ at α > 0, with P⊥ = I − WWᵀ (the literal reading). | Not given in the notes; solver I15 names P⊥SP⊥ the literal reading. Another reading would use the α-blended operator T_α of solver §2.1 in place of S. | adopted |
| `R61_stall_alpha0` | spec §7: "convergence: relative J improvement <10^-5 for 3 complete passes;" | At α = 0, J (= T) and the conditional F must both stall; a relative rise beyond `rise_tol` = 1e-8 is a change, not a stall. The R26 stationarity residuals are reported beside it. | Any negative improvement counts as a stall, on J alone (the most literal reading); it marks α = 0 trials converged while W still moves (found in the engine review; not given in the notes). | adopted |
| `R62_token_companion` | spec §3: "Report token-weighted coverage separately with its own mean and denominator." | The token-weighted companion curves use the training token-weighted means for the reconstruction and for the denominator. | Centre the token-weighted curves on the capture-weighted fit means, one set of means for both weightings (not given in the notes; the ledger's own contrast). | adopted |
| `R63_capture_date` | spec §10: "using ridge logistic regression with source, season, caption campaign and observed-support covariates; retain explicit missing categories." | The capture date is the census `captured_at` for census-matched captures inside [2000-01-01, inventory as-of date], else the manifest date of the capture's lowest-index row; it feeds the season and the badge diagnostics only. Unparsed dates stay missing and are counted with examples. | Manifest dates only (not given in the notes; the ledger's own contrast). In the inventory the manifest day equals the census day for 99.9999 % of 8,234,672 matched captures. | adopted |
| `R64_badge_day` | contract, Readings kept: "day × camera badge and creator are diagnostics." | Badge = source × capture day × camera make and model; rows without a known day (month resolution, which is every Google row) get no badge (−1). | A month-level badge, which would merge every Google capture of a month (not given in the notes; the ledger's own contrast). | adopted |
| `R65_stratum_edges` | spec §6: "The primary result uses verified independent groups; weaker-identity results are a separate stratum, not discarded corpus observations." · design note §1.6: "`verified_sequence`: every member capture is census-matched." | An unmatched `mapillary_expansion` frame without a pair edge would be `parent_only` (none exists: the cohort matches the census completely); a census-matched capture without a valid sequence id counts as verified (none exists); a group mixing matched and unmatched frames is `pair_only` with `mixed` = True (68 groups). | `pair_only` or a separate frame-only stratum for the first case; exclusion from the verified stratum for the second (not given in the notes; the ledger's own contrast). | adopted |
| `R66_nonfinite_l2` | spec §3: "Retained zero-code vectors are recorded separately: their normalized direction is undefined, so they provide no directional atom observation." | A retained cell whose stored token L2 is not finite is an identity error and is refused, in the smoke and in production (the inventory counts 0). | Exclude such cells as a separately counted status, which would be a new exclusion rule (not given in the notes; the ledger's own contrast). | adopted |
| `R67_fidelity` | amendment §3: "For each evaluated population use its own capture-weighted global mean only to calculate the **descriptive denominator** `D_eval=A_eval||x-μ_eval||²`." · "Define `R_T=1-T_eval/D_eval`. The primary numerical fidelity target is **R_T≥.95**." | D_eval = A_eval‖x − μ_eval‖² with the evaluated population's own capture-weighted global mean (never a scoring input); R_T = 1 − T_eval / D_eval; target 0.95, sensitivity 0.90; a candidate is fidelity-compatible if it reaches the target itself; when the budget cannot reach it, the partial rule (T − T_best) / D_eval ≤ 0.01 with sensitivities 0 and 0.005 and `fidelity_target_met = false`; framing baseline 1 − A_eval‖x − μ_c,train‖² / D_eval disclosed apart. R12 stays the pre-amendment denominator of the `moments.spectra` receipt. | The training-mean denominator of R12 and the one-standard-error T envelope (both superseded). Open detail, both computed: the token-weighted companion's numerator uses the model's capture-weighted training means ("Predictions and their errors always use training μ_c/W") or the training token-weighted means (R62). | amended: design recorded, certification pending (`fidelity_constraint`) |
| `R68_objective` | amendment §1.1: "The geographic data weight is exactly `ω_i δ_i`." · §1.2: "The scene update and primary query score are identical and use **no query GPS**" · "Update W and B against **this J**." | J = T + α (F_visual + β F_geo); F_visual = C[L_i(θ_i) + κ_i θ_iᵀΛθ_i] + λ_B R(B); F_geo = C[δ_i L_i(f(s_i))] + λ_f Σ_b‖U_b‖²; θ_i = (M_i + κ_iΛ)⁻¹ h_i; head normal equation Σ_i ω_i δ_i φ_i φ_iᵀ U M_i + λ_f U = Σ_i ω_i δ_i φ_i h_iᵀ, heads concatenated and fitted jointly; β = 0 is no geography; the α = 0 control freezes W and B before the heads. | The specification's coupling, in which the head term carried κ_i and the scene coefficients were shrunk toward f(s) (superseded). | amended: design recorded, certification pending (`shrinkage_vs_geographic_weight`) |
| `R69_footprint_matched_scores` | amendment §1.3: "**Do not compare unshrunk f to shrunk visual scores as though they have identical expectation.**" · "The head's prediction of the visual-only score for a known footprint is `Vᵀ(R_E f-m)`." | View prediction Vᵀ(R_E f − m) with R_E = (M_E + κ_EΛ)⁻¹ M_E applied by solves; place score Vᵀ(R_64 f − m) on the all-64-cell reference footprint, extrapolation flagged; the fusion coefficient (M_i + κ_iΛ)⁻¹(h_i + κ_iΛ f) is a separate product, never a training datum. | Comparing the unshrunk field f with shrunk visual scores (forbidden by the amendment). | amended: design recorded, certification pending (`shrinkage_vs_geographic_weight`) |
| `R70_lengths_and_ridge` | amendment §2.1: "Set the initial endpoints to powers of two bracketing the 10th percentile of positive other-group distance and the 90th percentile of positive random-pair distance, in metres. Include **every octave between them**." · "use the powers of ten from `10^(floor(log10(1/P_known))-1)` through 10, plus the old grid values, deduplicated" | Lower endpoint = the largest power of two not above the 10th percentile of positive nearest-other-group distances; upper endpoint = the smallest power of two not below the 90th percentile of positive random-pair distances; every octave between (0.5 m to 262,144 m, 20 lengths, on the fit partition; RESULTS); half octaves around the selected lengths once; one octave extension at a supported endpoint. λ_f: decades from 10^(floor(log10(1/P_known)) − 1) through 10 plus the registered grid; the identical raw λ_f when landmarks are doubled. | Nearest powers of two by rounding instead of enclosing ("bracketing" read as rounding; not adopted). | amended: design recorded, certification pending (`local_geographic_representation`) |
| `R71_local_features` | amendment §2.2: "For a length l, place a lattice with spacing `L=16l`, anchored at `(0,0)` in EPSG:2056." · §2.3: "A fitted approximation must attain **fit-weighted mean d≤.01 and at least 99% of fit mass with d≤.05**." | Overlapping bilinear windows v_b (at most four active, Σ v_b² = 1); per-window farthest-point landmarks from the unique fit coordinates (32, doubled; pools of 8,192 coordinate hashes, doubled); φ_b,raw(s) = v_b(s) k_l(s, Z_b) R_b⁻ᵀ; omitted local-kernel variance d_l(s) = 1 − Σ_b‖φ_b,raw(s)‖² on hashed audit panels of up to 65,536 fit and selection captures; localization probe (4,096 phases × 7 displacements × 16 directions, maximum error 0.01, L doubled on failure); landmark doubling tolerance 0.001 on |ΔG| / D_G and on the prediction-change energy. | A global Nyström head, allowed only if it passes the same numerical checks (amendment §2.2). | amended: design recorded, certification pending (`local_geographic_representation`) |
| `R72_output_rank` | amendment §2.4: "Each head may use `U_b=L_b D_bᵀ`, `D_bᵀD_b=I_r`, with D_b of size `(H+Q)×r`." · "At r=H+Q it must reproduce the unrestricted head's optimum to solver tolerance." | r = min(8, H+Q), then 16, 32, … up to H+Q; L solved by the head normal equation with DᵀM_iD and Dᵀh_i; D updated on its Stiefel constraint with direct-objective acceptance, initialised from a matrix-free randomized SVD of Σ ω δ φ_b,i h_iᵀ; a rank increment uses the paired G rule; stop after two unsupported increments or a measured resource boundary. | A dense features × (H+Q) coefficient matrix (forbidden when it does not fit); a truncation to the first r PCA axes (explicitly not this model). | amended: design recorded, certification pending (`local_geographic_representation`) |
| `R73_dependence_pilot` | amendment §4.2: "Define each diagnostic's range as the upper edge of the last resolved annulus with `|correlation|>.1`, provided at least three subsequent resolved annuli remain ≤.1." · "Freeze `b` as that largest range, and `B=max(10 km,2b)` before architecture/ridge/head selection." | Development panel scored by the Q = 0 PCA model of the opposite half (λ_a = 0.01, frozen 25 % S mask); correlograms of the T and S losses, of the signed residual vector and of the inverse-distance geographic residual (128, 64, 256 donors) on two pair designs (100,000 random ordered pairs; at most 100,000 nearest-neighbour edges); octave annuli merged to 200 distinct groups per endpoint; b = the largest closed range; B = max(10 km, 2 b); an unclosed nonconstant diagnostic leaves B = 10 km as a descriptive scaffold with dependence unresolved. Half ranks: the smallest rank whose retention reaches 0.95 on that half's own training data under R67's denominator. | The buffer from residual score correlations of the selected model with an upper confidence bound (the specification's estimator, superseded). | amended: design recorded, certification pending (`geographic_holdout_dependence`) |
| `R74_blocks_and_inference` | amendment §4.3: "Primary paired uncertainty is the envelope (minimum lower, maximum upper) of the four B-origin **capture-weighted ratio block-bootstrap** intervals using 1,000 shared resample vectors for both models." · "The primary confidence rule may be invoked only with a resolved range, at least 30 occupied blocks and `K_eff=(ΣN_j)^2/ΣN_j²≥30` at each primary origin, no block above 10% of eligible mass, and a nondegenerate resampling distribution." | Whole dependence groups assigned by median coordinate at sides B/2, B, 2B (lower bound 5 km) and four origins; replicate Σ c_j S_j / Σ c_j N_j; the S one-SE rule uses the largest SE across the B origins; a sensitivity without enough blocks gives "supported only at the registered block scale; broader-scale inference unresolved"; failed conditions give `inference_status = unresolved`, never a negative finding; leverage diagnostics omit the largest block and the largest creator. | One origin and the unweighted mean of block means (not adopted); the degenerate-bootstrap list of the design note (superseded). | amended: design recorded, certification pending (`geographic_holdout_dependence`) |
| `R75_territories` | amendment §4.4: "Replace the randomly scattered validation/test tiles with **five contiguous coordinate territories**." · "a node needing k leaves splits along its longest populated coordinate extent at the weighted quantile `floor(k/2)/k`" | Supported fit captures with equal mass; the cut is the midpoint of the positive gap whose left mass is nearest the quantile (ties: the lower coordinate; E before N); leaves LL, LR, RL, RRL, RRR; roles by hash of the path ids with purpose `geo-territory-role`; outer territories open; geographic-training groups = fit groups whose every known member lies in the training territories farther than b from the reserved rectangles, by actual member coordinates; targets selection-in-validation, calibration-in-validation, test-in-challenge. | The cut at the lower or upper coordinate of the gap instead of its midpoint (same assignment of every observed capture; not given in the amendment). | amended: design recorded, certification pending (`geographic_holdout_dependence`) |
| `R76_order` | amendment §5: "β=0 fits can start as soon as this path and its evaluation/driver are ready; they need not wait for completed local-head implementation." | Preparation and moments reused; baseline spectra and the dependence receipt; amended visual core and β = 0 fits; head screening on the full fit population with W and B frozen; joint α ∈ {0.25, 0.5, 1} × β ∈ {0.1, 1, 10} sequentially; Q increments against the incumbent; axes and fallbacks frozen before calibration; corpus products. | Waiting for the geographic modules before the first visual fit (rejected by the amendment). | amended |
| `R77_halves_kept` | amendment §4.1: "Keep the existing 10-km group-median hash halves for **two deterministic training refits** so current moments are reusable." · "Never pool their two estimates as two independent trials or use them to manufacture a confidence interval." | The halves of the partitions receipt (R14, value unchanged) serve the two deterministic training refits and the dependence pilot; their two estimates are never pooled as independent trials. | New halves from the dependence protocol (not needed: the amendment keeps the existing ones). | amended |

### Amended items: design recorded, certification pending

Codex's [amendment](multilevel_axis_amendment_20261002.md) resolves the four corrections. Amendment §7: "**Do not clear a pending flag merely because this document exists.** Store design-recorded and implementation-certified statuses separately."
`config.PENDING` therefore keeps two things apart for each item: `design` (the amendment's section and the CONTRACT /
READINGS entries that hold its values) and `certified` (false until the implementation has passed the amended checks of
amendment §6 on CPU and on the target card; then `value` is set and the certification receipt recorded here).

| `config.PENDING` item | Amendment | Readings | Blocks until certified |
|---|---|---|---|
| `local_geographic_representation` | §2 | R70, R71, R72 | every geographic head; joint geography; place estimates |
| `fidelity_constraint` | §3 | R67 | fidelity compatibility and the decisive capacity at selection (`fidelity`, `select`) |
| `shrinkage_vs_geographic_weight` | §1 | R68, R69 | the joint objective with geography; head fitting; footprint-matched scores |
| `geographic_holdout_dependence` | §4 | R73, R74, R75, R77 | block scheme and intervals (`dependence`, `select`); territories (`territories`); the geographic experiment |

- **Production refuses an uncertified item.** A stage that needs one calls `config.require_amendment(name, gen)` before
  any work; it raises `AmendmentPending` and the CLI exits with code 3.
  `config.generation('mlaxes_20261002', placeholder_amendments=True)` is refused, so the flag cannot reach production.
- **The smoke runs the amended design before certification, behind `--placeholder-amendments`.** `require_amendment`
  returns the design marked uncertified; the receipt records the mode (`uncertified`), binds the design values, and
  `verify` recomputes them from the recorded modes. The literal pre-review placeholders are gone.
- **What needs no item:** β = 0 visual fitting and the saving of per-view and per-capture losses (`development_fit`
  trials without heads). Selection (`select`) needs `fidelity_constraint` and `geographic_holdout_dependence`.
- **Receipts of the preparation stay valid.** They bind contract values per stage (`config.STAGE_BINDINGS`); the
  amendment's parameters and readings were added without touching the values those stages bind (R12 and R14 keep their
  recorded values; R67 and R77 hold the amended rules). Later stages bind every parameter, every reading and the
  amendment's sha256.
- **Certification record:** none yet (2026-10-02 16:04).

### Numerical settings

`config.NUMERICS` holds engineering choices. They never change an estimand; spec §12: "Only numerical batch sizes,
device assignment, shard sizes and implementation of mathematically equivalent solvers are Claude's choices." They are
hashed apart from the contract (`numerics_sha256` in `resolved_config.json`) and are not part of any stage binding,
so a NUMERICS edit stales no receipt; each receipt records the numerics hash and the command-line arguments of its
run. Code identity binds `schema.py`, `hashing.py` and the stage's own modules (`store.STAGE_MODULES`), not
`config.py`.

| Setting | Value | Role |
|---|---|---|
| `token_dtype`, `accumulate_dtype` | float32, float64 | Token values and batch GEMMs (fp16 bits are exact in float32); every accumulator, objective term, D × D and D × H product, Schur and kernel solve |
| `orthonormality_tol`, `constraint_tol` | 1e-12, 1e-10 | Tolerance on ‖WᵀW − I‖; tolerance on the other parameter constraints |
| `gpu_names` | card 0 = 5090, card 1 = 4090 | Physical indices under `CUDA_DEVICE_ORDER=PCI_BUS_ID` |
| `pair_budget` | 40,000,000 | Atom pairs per GPU batch of the Gram scatter (as `PAIR_BUDGET` in `sparse_atom_full_gram.py`) |
| `view_batch`, `eval_batch` | 8,192, 8,192 | Views per fitting batch and per evaluation batch |
| `cpu_threads`, `prep_threads`, `numba_threads` | 8, 8, 8 | Default thread counts beside the Biel jobs |
| `reserve_bytes` | out 20 GiB, fast 10 GiB, cold 20 GiB | Free space a stage must leave after its projected bytes (smoke: 1 GiB on each) |
| `progress_every_s`, `checkpoint_every_s` | 30, 600 | Progress JSON and checkpoint intervals, in seconds |
| `gpu_idle_minutes`, `gpu_poll_s` | 10, 30 | GPU slot idle minutes and poll seconds (`_gpu_slot.sh` sets the same defaults) |

Generation layout. Both generations use one hash namespace, `NS = mlaxes_20261002` (R51), so the smoke's split, sample
and task assignments equal production's for the same keys.

| | Production `mlaxes_20261002` | Smoke `mlaxes_smoke` |
|---|---|---|
| `out`: receipts, progress, rc, ledgers, configs, tables, report (ext4) | `graph_pipeline/outputs_v2_vitl_multilevel_axes_20261002/`, capped at 60 GiB | `graph_pipeline/outputs_v2_vitl_multilevel_axes_smoke/`, capped at 8 GiB |
| `fast`: subset archives, Gram matrices | `/media/jubooz/DISK_2/v2_multilevel_axes_20261002/` (ext4 NVMe) | `<out>/fast/` |
| `cold`: corpus score shards, archived Gram matrices | `/media/jubooz/Data_1/v2_multilevel_axes_20261002/` (exFAT: few large files, no symlinks) | `<out>/cold/` |
| Rows | all 16,576,564 | 16 archive parts: the first and last part of each of the 8 source cohorts (0, 163, 164, 173, 174, 352, 353, 452, 453, 483, 484, 604, 605, 696, 697, 2027) |
| Captures | every supported capture | 2,000 hash-drawn supported captures |
| Atoms | 32,768 | 4,096, through an atom map of the most active atoms of its fit stream |
| Development sample | 65,536 captures | 512 captures |
| H rungs; Q rungs | 64, 128, …, 4,096; 0, 4, 8, 16, 32, 64 | 8, 16, 32; 0, 2, 4 |
| Benchmark H; Q | 64, 256, 1,024, 2,048; 4, 16 | 8, 16, 32; 2, 4 |
| Pending amendments | refused, and `--placeholder-amendments` is refused | placeholders only behind `--placeholder-amendments` |

### Resume commands

Stage CLI, from `graph_pipeline/` with the `baukultur_vpr` Python (full help in the `cli.py` docstring):

```bash
cd /home/jubooz/landscape_signatures/graph_pipeline
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
$PY -m explanatory_axes.multilevel.cli <stage> --gen mlaxes_20261002 [--threads N] [--device cuda --card N] [--rebuild]
$PY -m explanatory_axes.multilevel.cli moments --part accumulate --gen mlaxes_20261002   # then --part spectra
$PY -m explanatory_axes.multilevel.cli verify <stage> --gen mlaxes_20261002 [--deep]
$PY -m explanatory_axes.multilevel.cli status --gen mlaxes_20261002
```

- Stages in order: `check`, `inventory`, `partitions`, `subsets`, `moments --part accumulate`, `moments --part spectra`,
  `benchmark`; then `development_fit`, `select`, `production_fit`, `calibrate`, `final_test`, `freeze`, `corpus_score`,
  `place_estimates`, `local_extensions`, `characterize`, `report`, which are not armed in production.
- `--gen` is required (`mlaxes_20261002` or `mlaxes_smoke`).
- A stage other than `check` whose receipt verifies does nothing; `--rebuild` rebuilds it. A stale receipt is
  reported, never reused.
- Exit codes: 0 done or nothing to do; 1 error (traceback); 2 refused (`--placeholder-amendments` given to the
  production generation, another process holds the stage lock, a receipt or one of its bindings fails, the
  free-space or test-access guard refuses, or the command line is incomplete or invalid); 3 waits for an amended
  specification.
- `verify <stage>` re-checks the receipt's generation, its bound contract values (recomputed from the recorded
  amendment modes), code hashes, input identities, upstream receipts (recursively), products and checkpoints. Every
  product carries its size, mtime, a hash of 64 sampled 1-MiB blocks and its complete sha256 (computed when the
  receipt is written). A plain verify checks size, mtime and the sampled blocks (a changed mtime triggers a full
  re-hash); `--deep` re-hashes every product completely against its sha256.
- `status` prints one line per stage (receipt time, progress, rc), the specification hash against the handoff hash,
  and which amendments are recorded.
- Under each generation's `out`: `receipts/<stage>.done.json`, `progress/<stage>.json`, `rc/<stage>.rc` (written by
  the drivers), `locks/<stage>.lock`, `resolved_config.json`.
- Smoke: `--gen mlaxes_smoke` on CPU, with `--placeholder-amendments` for stages that need a pending amendment. The
  flag only affects stages that call `require_amendment`; their receipts record the placeholder mode, and `verify` and
  `status` need no flag.

Drivers in `scripts/one_off/`. Read them before use; never edit one while its unit runs.

- `_gpu_slot.sh <0|1|any> <name> <command...>` waits until a card meets three conditions: every Biel S1b arm
  assigned to it has written its `S1_RC` (card 0: arm D; card 1: arms B, C, A; under
  `graph_pipeline/outputs_v2_vitl/attention_lane/place_model/s1b_biel_<arm>_20261002/`); it has had no compute
  process for `IDLE_MIN` = 10 consecutive minutes (poll `POLL` = 30 s); and the flock on
  `v2_data/gpu_locks/card<N>.lock` is free. It re-checks idleness inside the lock, writes
  `v2_data/gpu_locks/card<N>.owner.json` (lane, name, unit, pid, card, since, cmd), and runs the command with
  `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<N> PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True MLAXES_CARD=<N>`.
  On exit it removes the owner record, releases the lock and returns the command's rc. `any` takes the first card that
  qualifies. Biel jobs do not take this lock; the idle test protects them. Log: `v2_data/logs/mlaxes_20261002_gpu_slot.log`.
- `_run_mlaxes_20261002_prep.sh` (CPU, CUDA hidden) runs `inventory` → `partitions` → `subsets`, each through
  `_gated_run.sh` with RAM gates of 40, 24 and 16 GB (`GATE_INVENTORY`, `GATE_PARTITIONS`, `GATE_SUBSETS`) and
  `THREADS` threads (default 8). Each stage writes `<out>/rc/<stage>.rc`. The next stage starts only on rc 0 and a
  passing `cli verify`; a failed verify writes rc 9. On relaunch, a stage with rc 0 and a verifying receipt is
  skipped. `GEN` selects the generation (default `mlaxes_20261002`). Log: `v2_data/logs/<GEN>_prep.log`, with peak
  RSS and seconds per stage.
- `_run_mlaxes_20261002_bench.sh` waits for `subsets.rc` (polling every 120 s) and stops with exit 2 unless it is 0
  and `subsets` verifies. Unless `benchmark` already verifies, it requests one card through
  `_gpu_slot.sh any mlaxes-<GEN>-bench` and runs `_run_mlaxes_20261002_bench_gpu.sh` there; the card is released
  when that script returns. Then `moments --part spectra` runs on CPU through the RAM gate (`GATE_SPECTRA`, default
  56 GB; `THREADS` default 12), writes `moments.spectra.rc` and must verify. Log: `v2_data/logs/<GEN>_bench.log`.
- `_run_mlaxes_20261002_bench_gpu.sh` runs only inside `_gpu_slot.sh` (exit 64 otherwise). On the held card, with
  `--device cuda --card <N>`, it runs `check` (gate 8 GB) → `moments --part accumulate` (24 GB) → `benchmark`
  (24 GB), writing `check.rc`, `moments.accumulate.rc` and `benchmark.rc`. Every stage after `check` must verify
  before the next starts.

Launch lines, from the driver headers:

```bash
systemd-run --user --unit mlaxes-20261002-prep -p ManagedOOMPreference=avoid \
  --working-directory=/home/jubooz/landscape_signatures bash scripts/one_off/_run_mlaxes_20261002_prep.sh
systemd-run --user --unit mlaxes-20261002-bench -p ManagedOOMPreference=avoid \
  --working-directory=/home/jubooz/landscape_signatures bash scripts/one_off/_run_mlaxes_20261002_bench.sh
```

To resume, relaunch the same unit once it has stopped (`systemctl --user reset-failed <unit>` first if it ended
failed). The drivers skip every stage whose rc is 0 and whose receipt verifies. After a crash, the contract's health
gate comes first: "after any crash, products are counted and opened against their manifests before a resume."
