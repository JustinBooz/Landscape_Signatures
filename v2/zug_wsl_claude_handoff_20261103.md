# Zug WSL engineering handoff to Claude, 2026-11-03

The user explicitly directed: “pass this off to claude for engineering.” Claude owns engineering from this handoff. Codex is relinquishing implementation, not asking Claude to issue another work order back to Codex.

## User objective and correction

Original request: “I need to conduct a new experiment around the city of Zug. I need to test if the spatial differentiation produced by WSL (`/home/jubooz/landscape_signatures/geodata/WSL_Zug`) is recoverable using my models and street-level images. First, I would like to get as many image from the Zug study area as possible and then test alignment with my model, the training dataset, and the new images.”

The user subsequently said they did not understand what Codex had done or why. Codex explained that it had chosen raw DINOv3 and the frozen 2,112-coordinate national representation, then prematurely emphasized image-level WSL category readouts. That was an assistant implementation choice, not an explicit user definition of spatial recovery. The reported AP values are ranking metrics, not fractions of the WSL map recovered. The central spatial-recovery result remains unfinished. A photograph-feature spatial map alongside WSL was suggested in the explanation; the user has not separately approved a new algorithm or experimental redesign.

Read your existing `v2/zug_wsl_work_order_20261103.md`, but its assignment of coding to Codex is superseded by this ownership transfer. Reconcile that work order with the original objective and the correction above; do not equate finishing more centroid tests with automatically answering the spatial question. Continue useful authorized engineering rather than returning another planning loop. Explain concrete outputs and their purpose plainly.

## Authoritative checkout and storage

- Live repository: `/home/jubooz/landscape_signatures`. Start with its `AGENTS.md`, `v2/README.md`, `v2/CAMPAIGN_STATUS.md`, `v2/DECISIONS.md`, `v2/RESULTS.md` and `v2/zug_wsl_experiment_20261102.md`.
- Your existing session is `3563ba26-ff29-4aa7-8893-d4491230d136`, named `wsl-zug landscape convergence`, previously operating in `.claude/worktrees/zug-wsl-work-order`. That worktree does not necessarily contain the main checkout's untracked code and data links. Use the live paths explicitly.
- Bulk data: `/media/jubooz/Data_2/zug_wsl_20261102/`. Work/receipts: `/media/jubooz/Data_2/zug_wsl_20261102/work/`, linked as `/home/jubooz/landscape_signatures/v2_data/zug_wsl_20261102`.
- The user repeatedly requires mounted data disks for bulk storage. Root capacity is not the project limit. Inspect `/media/jubooz/` and use suitable versioned directories without asking again. Roughly 916+ GB remains on Data_2; recheck current capacity.
- Conda Python: `/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python`. Heavy jobs enter `scripts/one_off/_gated_run.sh`; GPU workers retain the existing card locks. No new paid compute is needed for this handoff.
- The main checkout has extensive unrelated dirty/untracked work. Preserve it. Do not do repository-wide cleanup, bypass hooks, or delete unrelated files to make global lint pass. No commit or push is needed to receive this handoff.
- WSL source and all derived diagnostics are internal/non-public. EPSG:2056; preserve every POLY membership. MAP-only gaps are unknown, not negatives. No dense N-by-N computation.

## Running work: transfer ownership without duplicating it

`zug-wsl-acquisition-20261102.service` is active, main PID 3029567 at the handoff read. It invokes `scripts/zug_wsl/run_acquisition.sh` through the central RAM gate. It is the sole writer to `work/acquisition.sqlite`, protected by `work/acquisition.lock`.

The 2026-11-03 13:42:58 UTC receipt recorded 3,869 downloaded captures: Mapillary 3,157; Apple 420 panoramas; Google 100 panoramas; Flickr 192. There were 5,129 stored parts / 4,302,607,013 asset bytes. Google discovery had completed 1,225/5,087 tiles and was still advancing. These are snapshots, not targets or independent observations. Commons has no successful downloads yet and remains a provider-specific problem. Panoramax has two metadata records and no image-fetch branch.

Current evidence and controls:

- `work/acquisition_counts.json`, `candidates.parquet`, `assets.parquet`, `acquisition.sqlite`.
- `work/acquisition_driver.log`, `logs/phase_receipts.tsv`, timestamped phase logs.
- `systemctl --user status zug-wsl-acquisition-20261102.service`.
- Requests, original bytes, checksums, source-native metadata versions, retry charges and provider cooldown events are durable. Completed imagery is reused; explicit `--verify-completed` checks its hashes.
- Existing operational guards are 1,000,000 requests, 500 GiB charged transfer, 50 GiB volume free-space floor, 2 requests/sec, and 3 attempts per request. These are implementation settings, not user-declared study-size or spending limits. Inspect before changing; never call them root-storage limits.

Do not launch another collector against the same ledger. If changing the running driver or transport, coordinate a resumable checkpoint/restart and retain provenance. Keep unaffected collection advancing.

## Existing code and failures already repaired

Everything for this lane is under `scripts/zug_wsl/` in the live checkout: inventory/held catalogue, acquisition/driver, alignment/raw comparison, development image preparation and encoders, coverage audit and report.

Two repair records must be read rather than repeating their diagnoses:

1. `work/maintenance/collector_repair_20261102T2135/REPAIR.json`: Google `headers=None`, cyclic panorama serialization, obsolete tile endpoint; Commons HTTP-200 error bodies cached forever; misleading successful discovery exits; repeated full metadata loads and archive rehashes. Google pixels and Commons metadata were live-tested. Original failures and source bodies remain preserved.
2. `work/maintenance/cooldown_repair_20261103/REPAIR.json`: a Commons HTTP429/600-second cooldown wrongly paused every provider, causing the collector to exit overnight. Cooldowns now use `state.not_before:<provider>`; deferred work exits 75; the driver skips only that provider, continues others, and waits for expiry if no other work advances. Legacy global state is retained as audit-only. The resumed job has demonstrably advanced through multiple sources and a Commons deferral. The then-current 66-test suite passed; read current files for later test additions.

The collector is serial and throughput is still modest. Both scheduling and encoder throughput deserve engineering attention; preserve source rules, identity, pixel/feature contracts and resumability when optimizing. The frozen development receipts must remain reproducible; build new production adapters/modules instead of silently changing their meaning.

## Completed analysis: preserve it, do not promote it to the final answer

- Reference footprint: supplied POLY+MAP union, approximately 205 km², 15 overlapping POLY types. It is not simply the municipal boundary. See `work/reference_inventory.json`.
- Existing corpus inventory: 212,889 original-coordinate image rows / 157,233 provider capture IDs. Canonical/repaired-coordinate feature joins differ. See `work/corpus_inventory.json` and `work/alignment/PREPARED.json`.
- Full national held-ID catalogue: `work/held_national_provider_ids.parquet` plus SHA receipt; 9,945,391 capture identities. Do not anti-join only against Zug.
- Existing exploratory comparison: `work/alignment/`, independently checked; numbers and exposure qualifications live in `v2/RESULTS.md`.
- `work/new_images/development001/`: 12 operational-check captures, all nine labelled examples share a3. Not a transfer result.
- `work/new_images/development002/`: completed 288 captures / 384 views, 256 Mapillary and 32 Apple panoramas. National supports 383 views; raw DINO supports 384. Matched comparison uses 261 labelled supported captures, 12 supported types / 53 type-fold cells. Both frozen encoders and comparison finished at 2026-11-03 00:05 UTC. The systemd development unit is complete/inactive; do not relaunch it unnecessarily.
- `development002/comparison/INDEPENDENT_AUDIT.json` checks file identities, features, baseline metrics and reconstructed separation. Exact capture/prior-development overlap is zero; near duplicates, unrecorded campaigns and pretraining exposure remain unresolved. AP differences from location are small/descriptive, with no uncertainty intervals. No final prospective recovery claim is justified.
- Latest full coverage audit: `work/coverage_audit/20261103T120527Z/COVERAGE_SUMMARY.json`. Its frozen count was 3,306, so live counts are now larger. Street providers covered 13/15 types; the sole i1 was unqualified Flickr and a2 absent. Do not mistake preflight availability for model support or observed landscape content.
- Internal report: `work/report.html`, refreshed by `scripts/zug_wsl/report.py`.

## Remaining engineering and completion criteria

The user's sequence still requires broad collection, honest model/training-data/new-image alignment, and an inspectable assessment of WSL spatial differentiation. Rolling features over the broader imagery, producer compatibility, capture/campaign and near-duplicate characterization, the prospective comparison and the actual spatial comparison are unfinished. Your work order has concrete starting modules and tests; its scientific choices remain assistant-authored and should be identified as such.

Take engineering ownership, inspect current state, and proceed on authorized work. Give the user a short plain-language account of what you will deliver and why. Do not make a small development cohort or a passing test suite the endpoint. Preserve useful outputs and running collection. Write `work/handoff/20261103/CLAUDE_ACK.md` when you have read this handoff and taken ownership, with your session ID and immediate engineering action.
