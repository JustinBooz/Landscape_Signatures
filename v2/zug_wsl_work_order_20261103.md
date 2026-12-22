# Zug WSL convergence study: work order (tasks and tests), 2026-11-03

**Internal. The WSL Zug prototype and every derived table stay non-public.** This page turns the
[registration](zug_wsl_experiment_20261102.md) into executable tasks with acceptance tests for the lane
worker (Codex). The registration defines the experiment; this page defines the next build. Progress
(running / finished / built / designed) is recorded only in `v2/CAMPAIGN_STATUS.md`; accepted numbers only
in `v2/RESULTS.md` after independent review. Nothing here changes a user ruling.

## 1. The question this build answers

"Convergence" between the WSL differentiation and our models is measured, not asserted. It has five parts.
The first two exist; the last three are this work order.

| Part | Measure | State |
|---|---|---|
| Existing corpus | per-type AP / ROC AUC of fixed centroid readouts (national 2112, raw DINOv3-7B 4096) vs prevalence, provider-family and coordinate-16NN controls; 1-km blocks, 250-m buffer, dependence groups purged | accepted (RESULTS 2026-11-02) |
| New captures, development | same readouts on 261 jointly supported new captures (dev002) | accepted as development (RESULTS 2026-11-03) |
| New captures, prospective | same readouts on a bound tranche of every eligible new capture, scored once, with dependence strata | T3 + T4 |
| Same-place persistence | agreement of the new capture's readout with the existing capture's out-of-fold readout at the same place (≤ 50 m), per type | T4 |
| Withheld-place generalization | readouts on new captures with no existing capture within 250 m, per type | T4 |

Every result is reported by type, with the support (positives, negatives, folds, groups) beside it. No type
is dropped; unsupported cells stay visible as unsupported. The readouts are fixed centroid margins and have
no tunable parameter, so nothing is selected on the tranche.

## 2. State at 2026-11-03 12:13 UTC (verified from the ledger and receipts)

| Item | Value |
|---|---|
| Collector | `zug-wsl-acquisition-20261102.service` running since 12:09 UTC through `_gated_run.sh` (12 GiB) |
| Downloaded captures | 3,326: Mapillary 2,957 (native, non-pano), Apple 220 (4 faces each), Google 50 (2:1 PNG), Flickr 99 (original) |
| Stored parts / bytes | 3,946 parts, 2.73 GB; Data_2 has 918 GB free |
| Unheld candidates still to fetch | Apple 166,954; Mapillary 115,165; Flickr 13,418; Google 3,858; Commons 2,033; Panoramax 2 |
| Development cohorts | dev001 12 captures; dev002 288 captures / 384 views, both encoders complete, independent audit complete |
| Encoder cost measured on dev002 | national CPU 16.5 s/view (one process); native7b 5.8 s/view on the 5090 via the gate |
| Eligible views now (before dev reuse) | ≈ 4,136 = 2,957 + 880 + 200 + 99 |
| Google inventory | 750 tiles done, 4,337 failed with `TypeError: 'NoneType' object is not a mapping` (adapter bug, not a provider limit) |
| Commons inventory | 1 tile failed (`cirrussearch-too-busy-error` retry ceiling); 11 candidates failed |
| WSL vintage | not recorded in `reference_inventory.json`; must be sourced (provider email / DORA report) or reported as unknown |
| Machine | 24 cores, 125 GB RAM (89 GB available), RTX 5090 (display GPU) + RTX 4090 (Biel API, light) |

Paths: bulk `/media/jubooz/Data_2/zug_wsl_20261102/`, work `v2_data/zug_wsl_20261102/` (link to `work/`),
code `scripts/zug_wsl/`, existing-corpus caches `v2_data/zug_wsl_20261102/alignment/`
(`raw_dino_capture_scores.npy` 132,975 × 4096, `capture_scores.npy` 155,351 × 2112,
`oof_1000m_buffer250m.npy` (4, 132,975, 15), `raw_dino_oof.npy` (6, 132,975, 15)), release registry
`/media/jubooz/EXTERNAL_1/mlaxes_local2048_release_20261007/captures_partition.parquet` (9,945,391 rows).

## 3. Rules that bind every task

1. **Frozen modules stay frozen.** `new_images.py`, `new_images_native7b.py`, `development_summary.py`,
   `alignment.py`, `raw_dino_comparison.py`, `inventory.py` carry sha bindings inside accepted receipts.
   Import them; never edit them. New behaviour lives in new modules.
2. **Label-blind selection.** No binding, eligibility or ordering step reads `geodata/WSL_Zug/*` or any
   `wsl_poly_*` column. Labels are joined only inside the comparison, after the manifest is frozen.
3. **Multi-label always.** Every POLY membership is kept; no argmax, no first-type reduction. MAP is a
   sensitivity only. Map-only gaps are unknown, never negatives.
4. **Nothing to providers but coordinates and public IDs.** No WSL attribute leaves the machine.
5. **Checkpointed, resumable, receipted.** Every stage writes a receipt that binds the code sha, the
   input snapshot shas, runtime versions and (for GPU) the card UUID. File existence is not completion;
   after any crash verify counts against the manifest, not receipts.
6. **Heavy work enters `scripts/one_off/_gated_run.sh`.** GPU work uses the released worker's card lock
   (5090). Long drivers run as `systemd-run --user` units with `--working-directory`. Never edit a
   running shell script: stop the unit, edit, smoke-test, relaunch.
7. **Thread caps.** CPU encoder shards set `OMP/OPENBLAS/MKL_NUM_THREADS=2`; never oversubscribe.
8. **No N×N.** Spatial matching uses KD-tree radius queries; visual near-duplicate checks only within a
   radius; null distributions use ≤ 1,000 sampled far pairs per family.
9. **Characterize, don't gate.** Dependence and near-duplicate flags are strata and columns. The only
   exclusions before scoring are exact identity or byte duplicates and the development cohorts.
10. **Numbers before interpretation.** Print the tables, read them, then write one paragraph. No names
    for types beyond the WSL `lt_name` verbatim; no prompts.
11. **Storage on Data_2**, receipts under the work link, nothing large in Git, nothing in `/tmp`.
12. **Tests run offline and light**: `cd scripts/zug_wsl && <conda python> -m pytest -q`. The existing 68
    tests stay green. New tests use synthetic frames and stub encoders; the one integration regression
    (T4) reads the dev002 outputs read-only and skips when they are absent.

## 4. Tasks

### T0. Register this work order (10 min)

Add one line to the Zug block of `v2/CAMPAIGN_STATUS.md` linking this page as the lane's work order.
No other document changes until a task finishes.

### T1. Rolling frozen-feature production for every eligible downloaded capture

**Goal.** Both frozen encoders over every eligible capture, resumable while the collector keeps adding
material, so the final prospective binding (T3) has features for everything acquired.

**Module.** `scripts/zug_wsl/features.py` with modes `prepare`, `national-cpu`, `native7b`, `ledger`.
Driver `scripts/zug_wsl/run_features.sh` (persistent user unit, phases through the gate, receipts per
phase as in `run_development002.sh`).

**Eligibility** (`features.eligible(candidates, assets, held_catalogue)`): status `downloaded`, `held == 0`,
provider in {mapillary, apple, google, flickr}, every asset part present with matching sha and bytes, and
absent from the complete national identity catalogue (Apple base id before `_` is also checked, as in
`new_images.prepare`). Captures already prepared in dev001/dev002 are **reused**, not re-encoded: their
view rows and feature vectors are copied from the cohort outputs with the cohort receipt sha as provenance.

**Views.** Delegate to `new_images.prepared_views` for Mapillary, Apple and Google. Flickr gets a native
branch in `features.py` only: one view, the original bytes unchanged, framing "original photograph;
encoder's bound centre-crop operator", columns `source_family="flickr_ugc"`, `ground_level_unverified=True`.
Refusals (bad geometry, missing calibration, magenta glitch) are recorded with reasons and counted; a
refused capture never silently disappears.

**Store** (`v2_data/zug_wsl_20261102/features/`): append-only `views.parquet` (view_key, capture_key,
provider, provider_id, view, input_path, input_sha256, e, n, captured_at, sequence_id, source_family,
flags, snapshot_id), `national_scores.npy` and `native7b_scores.npy` aligned to `views.parquet` row order,
per-view receipts under `national/<view_key>/` and `native7b/<view_key>/` (same validation as the dev
adapters), and `FEATURES_<snapshot>.json` with counts: candidates, eligible, reused, prepared, refused by
reason, national complete / unsupported, native complete, snapshot shas (candidates/assets parquet bytes,
held catalogue), code shas (`features.py`, `new_images.py`, `reproject_fix.py`), runtime versions, card UUID.

**Sharding.** National CPU runs as K worker processes, each `--shard k/K`, shard by
`sha256(view_key) mod K`; each shard writes only its own receipts. Certify K before launch (T7).

**Cost.** At measured rates: 4,136 views ≈ 19 h national CPU single-process (≈ 5 h at K = 4 if it scales),
≈ 6.7 h native7b. Re-time on the first 20 views of each path before forecasting; the forecast goes into
the receipt and CAMPAIGN_STATUS.

**Acceptance.** A `FEATURES_<snapshot>.json` whose counts reconcile: eligible = reused + prepared + refused;
`views.parquet` rows = national rows = native rows; every receipt validates; re-running the driver with no
new captures changes nothing (hash of store unchanged).

**Tests** (`test_features.py`, offline, stub encoders):
- `test_eligibility_excludes_held_undownloaded_catalogue_and_missing_assets`: five synthetic candidates;
  only the clean one is eligible; the Apple base-id catalogue hit is excluded; reasons are recorded.
- `test_development_captures_are_reused_byte_identically`: a fake dev cohort dir with PREPARED.json and
  npy; the store row equals the cohort row (`np.array_equal`) and carries the cohort receipt sha.
- `test_flickr_native_view_is_one_unchanged_file`: input sha equals asset sha; flags set; one view.
- `test_resume_skips_valid_receipts_and_refuses_changed_bytes`: valid receipt is not re-encoded (stub
  call count 0); a receipt whose `input_sha256` differs raises `ValueError`.
- `test_store_is_append_only`: second run with one new candidate adds exactly one row block; the hash of
  the previous rows and vectors is unchanged; row order of old rows unchanged.
- `test_shards_partition_views`: union of shards equals all view keys, pairwise disjoint, deterministic.
- `test_receipt_refuses_incomplete_store`: one missing per-view receipt makes `ledger` raise and write
  no `FEATURES_*.json`.
- `test_label_blind`: monkeypatch `geopandas.read_file` to raise; `prepare` and `ledger` still succeed.

### T2. Dependence and campaign qualification

**Goal.** Make capture/sequence, temporal, spatial and near-duplicate dependence explicit for every new
capture before any binding, as strata and groups, not as filters.

**Module.** `scripts/zug_wsl/dependence.py`; outputs under `v2_data/zug_wsl_20261102/dependence/`.

**Dates.** Parse per provider: Mapillary `captured_at` (ms epoch or ISO), Apple `date`, Google
`exact_image_metadata.date` {year, month, day|null} (month resolution when day is null), Flickr
`datetaken`. Record `captured_at_utc`, `date_resolution` ∈ {day, month, year, unknown}. Use
`Timedelta` division, never `int64 // 10**6` (pandas 3 datetime unit is microseconds).

**New-capture groups** (`new_capture_groups.parquet`: capture_key, rule_hits, new_group_id):
same provider and `sequence_id`; same provider, same creator/owner and same capture day; Apple same
`build_id` and same day, single-linkage within 100 m (KD-tree radius, bounded); Google same year-month,
single-linkage within 100 m; Flickr same owner and same day. Union-find over rule hits.

**Links to the release registry** (`release_group_links.parquet`): a new capture whose Mapillary
`sequence_id`, or `creator_id` + same day, occurs in `captures_partition.parquet` (filter by the study
bounds first, never a full scan into memory) inherits that `group_id` for purging.

**Existing-capture matches** (`existing_matches.parquet`): for each new capture, nearest existing
matched capture (from `alignment/raw_dino_matched_captures.parquet`) within 50 m and within 250 m:
capture_id, distance, existing source, existing year/season, date gap in days with the coarser
resolution of the two, and the WSL vintage gap once the vintage is known.

**Visual near-duplicates** (`visual_near_duplicates.parquet`, after T1 features exist): per new
capture, maximum cosine in raw-DINO space and in national space to existing captures within 100 m;
null distribution from ≤ 1,000 sampled pairs ≥ 5 km apart per provider family; declared thresholds
(cosine ≥ 0.98 raw) are **sensitivities** recorded as columns.

**Receipt** `DEPENDENCE.json`: counts per rule, group size distribution, match counts per radius,
near-duplicate counts per threshold, snapshot shas, code sha.

**Tests** (`test_dependence.py`):
- `test_dates_parse_all_provider_formats_and_resolution`: four provider records, incl. Google with
  `day: null` → month resolution; unparseable → null with `unknown`; a 2021-08-26 Apple date round-trips.
- `test_sequence_and_creator_day_rules_group`: two Mapillary rows same sequence → one group; same
  creator different day → different groups.
- `test_apple_same_day_chain_within_100m`: panoramas at 0, 80, 160 m same day → one group; 2 km → two.
- `test_union_find_merges_overlapping_rules`: a chain through two different rules yields one group id.
- `test_registry_link_filters_by_bounds`: a stub registry parquet with one row inside and one outside
  the study bounds; only the inside row can link.
- `test_nearest_existing_match_distance_and_gap`: known geometry → exact distance; gap uses coarser
  resolution; no match beyond 250 m gives null columns, not a dropped row.
- `test_near_duplicate_uses_radius_and_far_null`: identical vector at 10 m → cosine 1.0; the null sample
  contains only pairs ≥ 5 km; with 20,000 synthetic existing points the function finishes in < 2 s and
  never allocates an (n_new × n_existing) array (assert via a monkeypatched `np.empty`/shape check).

### T3. Bind prospective tranche 001

**Goal.** Freeze, label-blind, the set of new captures the prospective comparison scores, with every
exclusion and stratum recorded before any score exists.

**Module.** `scripts/zug_wsl/prospective.py bind --snapshot <FEATURES_*.json> --tranche prospective001`;
outputs under `v2_data/zug_wsl_20261102/new_images/prospective001/`.

**Tranche definition.** Every capture in the feature store whose views are complete in both encoders at
the named snapshot, **minus**: dev001/dev002 capture keys (they remain development material and are
reported separately), any national-registry identity overlap (must be zero, otherwise refuse), and
byte-identical duplicates across providers (keep the earliest provider record, record the other as
`duplicate_of`). Near-duplicates and dependence groups are columns, not exclusions.

**Strata columns** (from T2): `spatial_stratum` ∈ {matched_le_50m, matched_50_250m, unmatched_gt_250m};
`temporal_stratum` relative to the matched existing capture ∈ {earlier, contemporaneous (≤ 365 d),
later (> 365 d), unknown}; `wsl_vintage_stratum` ∈ {before, after, unknown}; `provider`;
`source_family`; `new_group_id`; `release_group_id`; `near_duplicate_raw_ge_0.98` (bool).

**Outputs.** `MANIFEST.parquet` sorted by capture_key; `BOUND.json` with manifest sha, snapshot shas,
dependence receipt sha, counts by provider, stratum and exclusion reason, code sha, `bound_utc`. After
`BOUND.json` exists the tranche is immutable: a re-bind with the same inputs returns it; different inputs
raise and point to a new tranche name. Later tranches (`prospective002`, …) cover captures acquired after
this snapshot; the final cohort is their union, reported per tranche and pooled.

**Tests** (`test_prospective.py`):
- `test_bind_is_label_blind`: `geopandas.read_file` monkeypatched to raise; bind succeeds.
- `test_bind_excludes_development_and_duplicates_with_reasons`: dev keys and a byte duplicate excluded,
  reasons counted; registry overlap raises.
- `test_strata_partition`: every manifest row has exactly one value per stratum column, including
  `unknown`; counts in `BOUND.json` equal the manifest.
- `test_bind_is_immutable_and_deterministic`: same inputs twice → same manifest sha; changed snapshot →
  `ValueError` naming a new tranche; shuffled input order → same manifest.

### T4. Prospective comparison, persistence and generalization

**Goal.** Score the bound tranche once with the frozen readouts; report by type and stratum; measure
same-place persistence; audit independently.

**Module.** `scripts/zug_wsl/prospective.py compare --tranche prospective001` and
`scripts/zug_wsl/verify_prospective.py`. Define a **query bundle** interface
(`query_captures` frame + `national` (n, 2112) + `raw` (n, 4096) + `supported_views`) with two builders:
`bundle_from_development(cohort_dir)` and `bundle_from_tranche(tranche_dir, feature_store)`. The
comparison consumes only the bundle, so the development regression below guarantees protocol identity.

**Protocol (identical to dev002).** Existing matched captures (132,975), `alignment.spatial_folds` at
1 km, `alignment.training_mask` with 250-m buffer and held-group purge, purge of release groups linked
to the tranche (T2), removal of training captures within 250 m of any query in the fold, five methods
(national centroid, raw centroid, prevalence, provider-family frequency, coordinate-16NN), per type per
fold metrics via `alignment.metrics`, macro only over the shared supported type-fold set.

**Additions, each its own table:**
- by `spatial_stratum`, `temporal_stratum`, `wsl_vintage_stratum`, `provider`, `source_family` and
  `near_duplicate` flag (metrics computed only where both labels occur within the stratum and fold);
- **persistence**: for queries with a match ≤ 50 m, per type Spearman and sign agreement between the new
  capture's centroid score and the matched existing capture's out-of-fold score from
  `oof_1000m_buffer250m.npy` (national) and `raw_dino_oof.npy` (raw), plus the AP of each on that subset;
- **group bootstrap intervals** for the macro AP per method: 1,000 resamples of `new_group_id` clusters
  (never single captures), 2.5/97.5 percentiles, reported as descriptive intervals. If the user does not
  approve intervals, report the point values only; the code path stays.

**Outputs** under `prospective001/comparison/`: `query_captures.parquet`, `class_readouts.parquet`,
`fold_metrics.parquet`, `stratum_metrics.parquet`, `persistence.parquet`, `bootstrap.parquet`,
`PROSPECTIVE_COMPARISON.json` (bindings: manifest sha, feature store shas, existing caches shas, code sha;
fold audits with minimum query/training distance and shared groups; support per type).
`verify_prospective.py` recomputes every metric from the parquet outputs with independent code, checks
all hashes and vectors, reconstructs training masks, and writes `INDEPENDENT_AUDIT.json` with
`max_metric_error` (must be 0.0) and the overlap counts (must be 0).

**Tests** (`test_prospective.py`, continued):
- `test_development_regression_reproduces_dev002` (integration, read-only, skipped if dev002 outputs are
  absent): `bundle_from_development(dev002)` through `compare` reproduces every supported value in
  `development002/comparison/fold_metrics.parquet` with max abs difference 0.0 and the same fold audits.
- `test_no_training_capture_within_250m_of_any_query` (synthetic): a training capture 100 m from a query
  is removed; one at 300 m is kept.
- `test_linked_release_groups_are_purged`: a training capture sharing a linked group id is removed.
- `test_macro_uses_shared_support_only`: a type supported for one method only is excluded from every
  method's macro; per-type rows remain.
- `test_stratum_metrics_require_both_labels`: a stratum with positives only is `supported=False` and
  present.
- `test_persistence_pairs_use_oof_of_the_matched_capture`: synthetic OOF array; the pair is formed with
  the matched capture's row, not the nearest in feature space.
- `test_bootstrap_resamples_groups`: all positives in one group → the interval is reported unsupported,
  not a point.
- `test_verify_recomputes_metrics_independently`: against the synthetic comparison output,
  `max_metric_error == 0`.

### T5. Report and documentation

Extend `report.py` with sections: feature store counts and forecast; dependence summary; tranche strata
table; per-type readouts for existing corpus, dev002 and prospective001 side by side with support;
persistence table; photographs for successes, counterexamples, boundary cases and gaps (≥ 3 per type
where available, chosen by rank within the readout, not by hand). Update the Zug block of
`CAMPAIGN_STATUS.md` after each finished task (dated). Write to `RESULTS.md` only after
`INDEPENDENT_AUDIT.json` shows zero error and the user has reviewed. Test: `test_report_renders_without_
network_or_gpu` on a synthetic work dir.

### T6. Collector stewardship and the acquisition ledger

1. **Google inventory bug.** 4,337 tiles fail with `TypeError: 'NoneType' object is not a mapping`.
   Reproduce offline from a stored tile response, fix in the adapter (a null record must be skipped and
   counted, not raised), add `test_google_tile_with_null_record_is_counted_not_fatal`, then stop the unit,
   smoke, relaunch. Record in `maintenance/google_inventory_repair_<ts>/REPAIR.json`.
2. **Commons** retries stay bounded by the existing cooldown logic; no change unless it stalls again.
3. **Throughput.** Before changing `--rps` or batch sizes, measure a round: wall time per phase from
   `phase_receipts.tsv`, bytes per request, provider response times. Change only with a written
   measurement, and only by stopping the unit first.
4. **Ledger** (`acquisition_ledger.py` → `acquisition_ledger/LEDGER_<ts>.json` + parquet): per provider
   candidate / downloaded / failed / deferred / incomplete-enumeration counts; per POLY type downloaded
   captures and 500-m cells; failed tile and candidate reasons grouped; whether enumeration is exhaustive
   per provider (Google history, Commons search). Tests: `test_ledger_counts_from_synthetic_sqlite`,
   `test_failed_tiles_mark_enumeration_incomplete`.

### T7. Timing and certification on the target devices

Before launching T1 at scale: encode 20 views on the national CPU path with K = 1 and K = 4 shards and
assert identical vectors (`np.array_equal`) and record s/view per K; encode 20 views on native7b and
record s/view and peak VRAM; write `features/CERTIFICATION.json`. The forecast in T1 uses these numbers.
Test: `test_certification_refuses_nonidentical_shard_outputs` (synthetic).

## 5. Order and chain

T0 → T7 → T1 (launch; long) ∥ T2 metadata parts ∥ T6 → T2 visual part (after T1) → T3 → T4 → T5.
Build the chain into one driver, `run_prospective001.sh`, phases through the gate with receipts:
`features-ledger → dependence → bind → compare → verify → report`. Each phase is skippable when its
receipt validates. The driver refuses to run `bind` if `FEATURES_*.json` is older than the feature store.

## 6. Definition of done for this work order

- `FEATURES_<snapshot>.json` reconciles and every view has both encoders or a recorded refusal.
- `DEPENDENCE.json`, `BOUND.json`, `PROSPECTIVE_COMPARISON.json` and `INDEPENDENT_AUDIT.json`
  (`max_metric_error == 0.0`, zero overlaps) exist for `prospective001`.
- `report.html` shows the side-by-side per-type table with support and the persistence table.
- `CAMPAIGN_STATUS.md` Zug block lists each finished stage with date, counts and paths.
- All tests green: the existing 68 plus the new ones.
- The collector is still running or its ledger states exactly what is missing and why.

Not done by this work order: the final pooled cohort (waits for acquisition to finish), any RESULTS entry
(waits for review), and any interpretation of a positive score as landscape meaning (needs the
photographs from T5 and the counterexamples beside them).

## 7. Do not

- Edit the frozen modules listed in rule 1, the model weights, or the public services.
- Select, filter or order captures using WSL labels or scores.
- Run GPU work outside the gate and the released worker's card lock; use the 4090 only if the Biel API
  is confirmed idle and the card UUID is recorded.
- Reduce overlapping memberships to one label anywhere, including plots.
- Write RESULTS numbers before the independent audit and the user's review.
- Use `pkill -f`; stop units with `systemctl --user stop`.
- Forecast from a single view; time full rows first.
