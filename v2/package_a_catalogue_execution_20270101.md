# Package A: countrywide catalogue execution

**Selected and STOPPED BY USER on 1 January 2027.** The historical service and first-shard snapshot are recorded below. This report covers the spatial mapping lane only. The [production protocol](package_a_catalogue_protocol_20270101.md) and [accepted retrieval qualification](package_a_tiled_retrieval_results_20270101.md) remain unchanged.

## Current disposition

The user stopped this exhaustive baseline to prioritize a learned graph model. The service is inactive and its writer exited with code 0 after draining already admitted work: **55,120 captures, 3,445 chunks, 330,522 applicable searches** retained. No completed payload was removed or changed. `STOPPED_BY_USER.json` in the catalogue output root records the clean stop and preserved progress. Do not resume this job from the historical instructions below without a new user selection. The [graph objective/validation design](pedestrian_graph_model_objective_validation_20270101.md) is the current spatial handoff. The following execution/scaling/launch sections are historical evidence.

## Contribution and population

The catalogue makes distant visual analogues and counterexamples available throughout the eligible Swiss panorama population, comparing each place's local description with its added 500 m pedestrian context. It preserves all 2,112 October-model coordinates and the original scores. It will support examining which qualities recur across distant places, and whether local similarity is accompanied by similar reachable surroundings. It does not establish shared human experience or contiguous signature regions.

Production covers 1,298,354 attached local queries and 1,296,650 available context queries, each targeting Google, Mapillary and Apple separately: **7,785,012 applicable searches**. Each returns raw and diversity top eight under the unchanged 100 km separation and different-recorded-group rules. Diversity uses one result per recorded group and occupied 1 km cell. Local scores remain float32; context means and final distances remain float64. The 1,704 zero-context anchors retain local results with explicit context absence. The existing map retains 624,151 unattached permitted local observations with unresolved attachment; they are outside this catalogue. This production pass uses the 500 m context; the other completed context radii remain retained.

## Measured worker selection

The fixed 192-query panel supplied 1,152 identical searches per worker count. The predetermined mixed order was 16, 24, 8, 20, 12; each count ran four balanced quartiles. All counts preserved ordered saved rankings and passed memory/resource checks.

| Numerical workers | Warm wall, seconds |
|---:|---:|
| 8 | 138.612 |
| **12, selected** | **137.417** |
| 16 | 140.098 |
| 20 | 142.550 |
| 24 | 148.460 |

Twelve is the fastest **observed** count, only 0.86% faster than eight. One pass per count does not prove a general optimum. Extra processes did not improve this workload materially. The full machine has 24 CPU cores; no CPU quota is imposed. Existing GPU services remain available because this retrieval path uses CPU indexes.

Source/support/provider reweighting projects **10.895 days for 7,779,900 supported searches**, excluding 5,112 zero-context local searches and production overhead. This is a planning estimate, not a deadline. The change from the earlier roughly 18-day estimate principally reflects the broader timing panel; it is not a demonstrated speed gain. Production progress provides an elapsed-work extrapolation whose early values are especially sensitive to capture-ID ordering and geographic cost.

The scaling job took 768.6 seconds including startup and all counts. Peak measured cgroup memory was 33.02 GiB; sampled host availability stayed above 67.96 GiB. No memory-high, maximum or OOM events occurred. The transient I/O-pressure trigger at 16 workers was investigated: new full-stall time was 0.448% of that count's elapsed time including startup, with no sustained warm stall. Both existing map services responded below 0.025 seconds during the recorded checks.

## Independent checks and resource policy

Sol implemented scaling and persistence in separate files, with an independent Sol reviewer. Actual Claude Fable reviewed the operational design; its changes were incorporated before execution. Nine synthetic persistence tests passed. The real fixed-16 smoke compared all **96 saved searches**, with identical ordered raw/diversity IDs and **zero final-distance error**. Resume with a different worker count preserved both accepted shard files, including their identity and modification times. The final wrapper has independent review. These checks qualify the changed execution path; they do not repeat or replace the earlier scientific retrieval audit.

The first production shard also passed identity, schema, precision and all saved-match eligibility checks: 1,536 raw/diverse match slots, minimum geographic separation 101.29 km. The independent metadata checker initially omitted 15 query rows from its cache; one corrected retry passed the row constraints but tested only combined group/cell tuples. The coordinator completed the two separate uniqueness assertions for all 96 diversity lists, with no violations. Both incomplete receipts and the final checks remain retained. Conservative combined metadata/roster/payload reads were 431.1 MB, within the explicitly expanded coordinator allowances; no production search was retried.

Production uses 12 numerical workers, one library thread each, read-only shared indexes and fields, and at most 24 pending 16-query chunks. Each chunk is atomically saved with a checksum and receipt. The existing memory gate requires 80 GiB available before admission. Coordinator-selected MemoryHigh 72 GiB and MemoryMax 80 GiB allow approximately 56.3 GiB of combined index/array payload plus overhead while preserving host headroom; the writer also stops admitting work below 16 GiB host availability or upon cgroup memory-pressure events. These are physical safeguards, not user spending limits. No data deletion, precision reduction, paid compute or extra storage is involved.

## Live execution and resumption

The numerical service is `landscape-spatial-a-catalogue-20270101.service`. Its sleep inhibitor keeps the workstation awake during the finite job; user-manager lingering is enabled. It writes resources and progress every 30 seconds without paid agent polling. The agent heartbeat stays paused and B–D are unselected.

Output root on EXTERNAL_2:
`landscape_qualification_20261223/codex/national_network_conditioning_20261230/package_a_national_20261231/catalogue_20270101/`

- `production_job/production_attempt1.json`: actual process state, writer PID, resources and latest progress.
- `full/progress.json`: completed rows/searches, remaining estimate and any pause reason.
- `full/shards/`: completed numerical outputs and immutable receipts.
- `production_job/execution_plan.json` and `launch.sh`: exact source-bound invocation and physical resource settings.
- `review/empirical_launch_acceptance.json`: independent scaling and smoke acceptance.
- `review/initial_production_shard.json`, `initial_production_eligibility_retry.json` and `coordinator_first_shard_diversity.json`: first-shard checks, diagnosed checker interruption and completed assertions.

The transient service does not restart automatically after a reboot or failure. Completed shards remain reusable. To resume, first confirm the original unit/writer is stopped, preserve attempt 1, and make a new execution plan with an incremented attempt number; retain the same scientific binding, output directory and reviewed sources. Submit that new attempt through the same memory gate. The writer validates and skips accepted shards; do not delete attempt claims or old failure evidence. A single run lock also prevents duplicate production.

**Launch snapshot, 2027-01-01T00:34:17.499261+00:00: RUNNING.** Writer PID `2756217` has completed **992 locations / 5,952 searches / 62 durable chunks**. No pause or memory-pressure event is recorded; host availability is 71.13 GiB. This is a timestamped launch observation, not the current total; use the live progress path above for subsequent work.

## Remaining handoff

Historical completion requirements, now unselected: after numerical completion, validate exhaustive query/channel/provider coverage and shard bindings, summarize shortfalls and support, and connect the countrywide catalogue to the comparison viewer. Those finite completion tasks remain part of selected Package A. Existing map and sampled match viewer remain usable meanwhile. National A is **not complete** until that evidence and browsable product are delivered. No successor experiment or automatic heartbeat is started.

Evidence is bound in [the execution checkpoint](qualification_package_a_catalogue_checkpoint_20270101.json). Fable's recorded list-price estimate for its 32.29-second review is $10.1923; actual charges/account credits are unknown. No new scientific method, source-score extraction or context materialization was run in this execution package.
