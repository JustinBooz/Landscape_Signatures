# National A: corrected distant-match search passes qualification

**Completed 1 January 2027, spatial mapping lane.** [Inspect the matched locations](http://127.0.0.1:8767/matches.html) · [Download every saved ranking](http://127.0.0.1:8767/matches.csv) · [Bound checkpoint](qualification_package_a_tiled_checkpoint_20270101.json) · [Frozen method](package_a_tiled_retrieval_protocol_20261231.md).

The replacement search passes all registered fresh-panel and zero-context gates. It can retrieve distant analogues of original panorama scores and corrected **500 m pedestrian-context means** while preserving all 2,112 October-model coordinates. This removes the previous retrieval-method barrier to a countrywide catalogue. It establishes search accuracy on the fixed audit panels, not landscape meaning, independent human experience or new signature regions.

The reference pools contain every eligible attached local observation (1,298,354) and every available corrected 500 m context (1,296,650). Each partner is at least 100 km away and in a different recorded group. Google, Mapillary and Apple are searched separately. Source float32 local scores and float64 means are preserved; final distances use float64 arithmetic. No population threshold was restored to hide sparse descriptive contexts. The existing four-scale map and unresolved-attachment layer remain available. The 624,151 permitted local-score observations without an accepted network attachment remain visible there, but are outside this attached catalogue population; their context is unresolved, not demonstrated absent.

| Audit population and channel | Query/provider comparisons | Mean raw recall@8 | Mean diversity recall@8 | Lowest evaluable source/support/provider mean |
|---|---:|---:|---:|---:|
| Fresh 192 queries, local | 576 | 99.9783% | 99.9783% | 99.4792% |
| Fresh 192 queries, 500 m context | 576 | 100% | 100% | 100% |
| Earlier 144 queries, local diagnostic | 432 | 99.9421% | 99.9421% | 97.7273% |
| Earlier queries with context, diagnostic | 411 | 100% | 100% | 100% |
| Fresh 16 zero-context queries, local | 48 | 99.7396% | 99.7396% | 96.8750% |

There are **2,043 complete comparisons**. Seven earlier diagnostic queries have no descriptive context, so their 21 context/provider comparisons are explicitly unavailable. Every evaluated list contains eight eligible entries; there are no shortfalls. In the fresh panel, one local Apple-target comparison misses one exact neighbour; its individual recall is 87.5%, despite the corresponding stratum passing. Thus passage is not a claim of perfect accuracy at every national position. The fresh panels are geographically distributed engineering qualifications, not probability samples of Swiss area.

Independent saved-ID accounting checked all comparisons and admission decisions. A separate implementation reconstructed the complete exact rankings for the preselected lowest-ID query in each original source, both channels and all three providers: all 24 comparisons passed with exact ID agreement and distance tolerance 1e-10. The eight-worker probe reproduced all 96 selected serial search lists exactly. Synthetic tests covered boundary geometry, source precision, group filtering, diversity beyond the first eight candidates, and adaptive candidate exhaustion. Actual Claude Fable reviewed the design before outcomes; its boundary/candidate-composition recommendations were incorporated. No empirical retry or outcome-driven parameter change occurred.

The inspector shows local and context matches side by side for all 352 query locations, with exact-reference switching, provider controls, coordinates, donor counts and recall. The CSV contains 65,376 ranking rows and 20,005 distinct capture IDs. Every exported ID/distance was checked against the audit, and the browser's ordinary and zero-context views were exercised. Diversity means one entry per recorded group and occupied 1 km cell; it does **not** impose a minimum 1 km separation. Nearby entries can straddle cell boundaries, and their contexts can share donors. Comparison lines are not walking routes. Existing photographed examples remain in the [sampled Package A atlas](package_a_results_20261231.md).

As an explicitly post-hoc descriptive inspection of the fresh panel, the first local and context match differs in all 576 query/provider pairs, and their diverse top-eight lists have mean overlap 0.390625%. This shows that the two lookup channels return substantially different relationships. It does not establish that the differences are perceptually meaningful, independent of acquisition density, or a benefit over a non-network spatial control. No inference or admission gate depends on this inspection statistic.

| Completed work | Measured wall time |
|---|---:|
| Metadata-only query freeze | 4.1 s |
| 130 full-coordinate tile indexes | 227.1 s |
| Complete exact-reference audit | 3,966.4 s (66.1 min) |
| Serial cost summary | 4.4 s |
| Independent saved-ID accounting | 0.23 s |
| Fixed original-array replay | 33.2 s |
| Parallel probe, including input/index loading | 56.3 s |
| Match export | 4.8 s |

The numerical phases total 71.6 minutes, excluding queue waits, agent work and browser inspection. Retained output is 22.31 GB, including 22.25 GB of reusable indexes. The largest reported process RSS is 55.69 GiB; the largest cgroup charge is 38.43 GiB. These are different accounting views: mapped/shared pages need not be charged to the process's current cgroup, and worker RSS must not be summed as unique physical memory. There were no memory-high, OOM or throttle events. Inputs, precision, protected partitions and existing services were preserved. No paid compute, new model or new imagery was used. Claude's retained receipt contains a list-price estimate of $8.5007144; actual charges/credits and total agent-token cost are unavailable. This is not a user-set budget.

**Production decision: admit the unchanged method and the measured eight-worker resource route; countrywide catalogue execution remains the next user-managed task.** The 96 fixed searches took 16.62 seconds after pool setup, with 7.82 effective concurrent workers. Reweighting the measured source/support/provider/channel times to the supported national population gives **18.29 days** for its 7,779,900 searches. The additional 5,112 local-only searches for zero-context anchors are outside that parallel estimate. The estimate also excludes production serialization, interruptions and sustained-throughput changes. It is a roughly three-week planning estimate, not a deadline or a hard resource ceiling. The earlier scalar-loop projection of 44.7 days is not the workstation ETA.

The compact countrywide raw/diverse IDs plus float64 distances require about **1.99 GB**, before metadata, manifests and diagnostic samples. Available mounted storage is sufficient. Retain the current indexes and means; do not regenerate fields or delete data. Implement checkpointed, resumable countrywide output, retain all eligible query rows, and measure sustained throughput as it progresses. More concurrency or batched execution can be assessed as scheduling changes within physical limits; no reduced precision, narrower geography or new scientific qualification cycle is required by this result. Store compact outputs rather than replicating the full audit's per-query exact-truth and tile traces nationwide.

This closes the selected partitioned-search qualification. National A is still incomplete because the countrywide catalogue has not run. The 100/250/1,000 m fields already exist, but retrieval at those additional radii was not tested here and is not included in the 18-day estimate. Packages B–D, independent regional evidence and the separate panorama/family programme are not completed by this handoff. Automation remains paused.

All receipts, exact and candidate rankings, per-stratum gates, frozen IDs, sources and actual costs are indexed in the checkpoint. Original global/strict-context results remain valid at their former scope; this replacement changes both the context definition and candidate method, so its improvement cannot be attributed to tiling alone.
