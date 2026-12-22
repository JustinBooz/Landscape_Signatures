# Later-stage interface requirements (implementation incomplete at 2026-10-02 review)

Stages: `development_fit`, `select`, `production_fit`, `calibrate`, `final_test`, `freeze`, `corpus_score`,
`place_estimates`, `local_extensions`, `characterize`, `report` (contract "Stages (corrected order)"). These are required
interfaces, not completed stage implementations or smoke certificates. Their modules were absent at the review.
The scientific amendments are now specified in `v2/multilevel_axis_amendment_20261002.md`; production use still requires
implementation and certification. Read `INTERFACES.md` (core APIs) first and the real
code of the core modules (`model.py`, `geo.py`, `archive.py`, `identity.py`, `moments.py`); where this file and the code
differ on a core API, the code governs and you report the difference.

Governing order: **`v2/multilevel_axis_amendment_20261002.md`** > contract `v2/multilevel_axis_implementation_20261002.md` (supersession table + reading ledger) > review
`v2/multilevel_axis_plan_review_20261002.md` > spec `v2/multilevel_axis_model_design_20261001.md` > design notes
(`identity_partition_selection_design.md` §3-§9 for metrics, bootstrap, search, calibration, final test, naming, local).

## Which stage needs which amendment (production refuses until recorded)

| Stage / function | Pending item(s) it calls `require_amendment` for |
|---|---|
| any interval or decision (bootstrap block scheme) | `geographic_holdout_dependence` |
| T-compatibility (rule 1) and selection among alpha > 0 models | `fidelity_constraint` |
| any geographic head, joint geography, G, I, place estimates, product 2 | `local_geographic_representation`, `shrinkage_vs_geographic_weight` |
| halves (R14, provisional) used by decisive refits | `geographic_holdout_dependence` (only to confirm the halves; the provisional halves exist) |
This table is superseded by the amendment's dependency rules: beta=0 fitting can start when its path/driver/evaluation
are ready, without waiting for local heads or geographic-territory confirmation. The block protocol is designed now;
its training-only diagnostic and saved metadata still have to be computed before competitive selection.

## Shared formats

- Trial config (`fit.TrialConfig`, frozen dataclass): `stream` ('dev' | 'fit' | 'fitA' | 'fitB'), `H`, `Q`, `alpha`,
  `lambda_a`, `lambda_q`, `lambda_B`, `lambda_f`, `heads` (tuple of (length_m, landmarks) or ()), `init` ('pca' |
  'closed_form' | 'warm_r64' | 'extend:<hash>' | 'reinit:<seed>'), `reassign_positions` (bool, R23 control), `seed`,
  `max_passes`. `cfg.hash()` = sha256 of its canonical JSON (the configuration hash used everywhere).
- Trial directory `out/trials/<hash>/`: `config.json`, `checkpoint.pt` (model.save_checkpoint; resumable per pass),
  `trace.json` (pass log rows from model.run_passes: every accepted/rejected step, J terms, stationarity residuals,
  convergence status: converged | unconverged | failed), `state.pt` (final state; may be dropped for closed-form trials
  whose state is a deterministic function of moments, with the recipe recorded), `done.json` (gpu_seconds, passes,
  device, card, timings), `losses/<stream>_views.npz` and `losses/<stream>_captures.parquet`.
- Per-view losses (`evaluate.view_losses`): npz keyed by sorted `global_index`: T `t`, `d0`, `d1` (and `t_cuts` for
  H-cuts); S `s`, `s0`, `n_query`, `n_context`, `s_eligible`; G `g` per head candidate (only with heads); all float64
  for decisive models, float32 otherwise. Per-capture table (`evaluate.capture_losses`): `capture_id`, `group_id`,
  per metric the equal-view-weight mean over the capture's task-eligible views, `n_views_<metric>`; task denominators
  (captures, views, query cells, mass without a task) in its json sidecar.
- Block scheme (`evaluate.block_scheme(store, name)` -> Series group_id -> block id): production requires
  `geographic_holdout_dependence`; smoke placeholder 'placeholder_10km' = 10-km block of the group coordinate median.
- Paired bootstrap (`evaluate.paired_bootstrap(cand, comp, blocks, R, purpose)`): ratio estimator over blocks
  (ids design §4.1), deterministic resample counts from `store.stream`, returns delta, paired SE, 95 % percentile
  interval, one-sided p, K, K_eff, G_eff, largest block and group shares, `degenerate` flag (ids §4.2 list; review §7:
  sparse-block results stay descriptive). Applied afterwards to saved per-capture losses only (no model pass).
- Search ledger `out/search/ledger.parquet`: one row per trial (hash, block B1..B7, config, status, gpu_seconds,
  converged, T/S/G on selection, rule outcomes). Budget meter `out/search/budget.json` (R15).
- Selection `out/select/selection.json`: provisional winner, every claim with its registered comparator and fallback,
  failed increments, unsearched capacity, production fit list, the full T/S/G trade-off frontier (`frontier.parquet`).
- Production `out/production/<role>/` (roles: winner, each comparator/fallback, halfA, halfB, reinit) with state and
  losses; `out/production/axes/<role>.npz` = frozen patch rotation R, scene V, d, m, signs, score scales (R19);
  `claims.json` (claims table, ids design §5.7, with the contract's corrections); the production_fit receipt's
  `extra.claims_freeze_sha256` = sha256 of the claims-freeze bundle (claims.json, axes, state hashes, configs) - the
  key `store.open_test_block` requires.
- Calibration `out/calibration/<role>/`: product 1 per axis and level (coefficients, standardisation, offsets), product 3
  stability json; product 2 only with heads.
- Final test `out/final_test/final_test.json` (+ per-view arrays): claims outcomes, fallbacks applied, coverage.
- Instrument `out/freeze/instrument.json`: the sealed instrument (winner or the predefined fallback per failed claim), its
  axes package, claim statuses, F3 hash. No new coordinates.
- Corpus scores on `gen.cold` (exFAT: few large files): `scores/scores_<k>.npy` float16 (n_views x K) shards with
  `scores/index.parquet` (global_index, shard, row) on `gen.out`; capture means and spreads parquet; zero-support ledger;
  coverage tables (fit coverage vs score coverage); exact on-demand scorer `score.score_views(store, rows)`.

## Modules

- `evaluate.py`: view_losses, capture_losses, block_scheme, paired_bootstrap, reassign_positions(batch, purpose)
  (deterministic per-view permutation of usable cells, R23), arrangement_effect, stratum splits (identity strata,
  sources, support bands) as functions of saved arrays.
- `fit.py`: TrialConfig, init_state (PCA / closed form / warm start r64 orthonormalised / rank extension / reinit), run_trial
  (closed form at Q = 0 without heads; otherwise model.run_passes with a checkpoint per pass and resume), evaluate on
  requested streams, trial directory as above; GPU-seconds metered.
- `search.py`: run_development_fit (queue B1-B7 per ids design §5.3 with the contract's corrections: alpha only at step 4
  (R13), Q rungs against the incumbent (R24), adequate Q = 0 control (R36), penalty coordinate descent (R37), budget
  (R15) with reservations, unsearched entries recorded), run_select (rules as functions over saved per-capture losses:
  rule 2 (R35), 3 (R23/R36), 4, 5, 6 (R11, R21), 7 (R24); t_compatible -> require_amendment('fidelity_constraint')).
- `production.py`: run (stage production_fit): production fits of the selection's list on the full fit stream (and
  halves, reinit); rules 3, 4, 6 re-applied on selection (R47); axes package for the winner and EVERY fallback (R19,
  review §4); claims table frozen; claims_freeze_sha256 in the receipt extra.
- `calibrate.py`: run: product 1 (missing-support envelope; reference views = intact views of held-out captures; real
  footprints from footprints.parquet by stratum + random thinning; predictors R20 incl. the 64 regularised cell indicators
  and |score|; per axis, tau and levels per spec §5; offset on the calibration split by the capture-level maximum
  residual), product 3 (subspace angles, eigenvalue families, held-out score stability; continuous measures, R22), product
  2 behind the geographic amendments; for the winner and every fallback, on their frozen axes.
- `final_test.py`: run: `store.open_test_block('capture_track_test', 'final_test')` once; T, S (G, I with heads) on test
  for winner, comparators, halves, reinit; claims vs registered comparators at the frozen block scheme; envelope
  coverage; fallbacks applied as predefined.
- `freeze.py`: run: seals provenance and claim status (F3); the instrument is the tested one.
- `score.py`: run (corpus_score): every supported view of the corpus (all partitions) scored visual-only with the frozen
  instrument; float16 shards + exact on-demand function (R18); capture means and within-capture spread; support
  diagnostics; zero-support ledger; fit coverage and score coverage reported side by side.
- `place.py`: run (place_estimates): model place estimates only with the geographic amendments; observed visual-only
  neighbour distributions and the field/site atlas refresh (spec §11) from frozen quantile selections.
- `local.py`: run (local_extensions): routes 1 and 2 of spec §10 on the 483 registered contexts (R43), held-out gains
  against matched-rank global comparators, BH over the registered family, confirmation block 'local_extensions'.
- `naming.py`: run (characterize): language heads per (axis, term) (R17), selection/calibration/test roles, cards
  (deterministic low/middle/high bands), statuses (uncharacterized | caption-supported candidate; never photographically
  reviewed), CLS unavailable record (R46), blinded review packets generated but not scored.
- `report.py`: run: internal HTML report (capacity/coverage/trade-off tables, claims, uncertainty, axes with fields and
  cards, local extensions, limitations, every pending item named); never the public website.
