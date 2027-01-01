**Current disposition, 1 January 2027:** catalogue production was subsequently stopped by the user. Completed comparisons and the remote viewer remain available as an incomplete baseline. The [graph-model objective/validation design](pedestrian_graph_model_objective_validation_20270101.md) now owns the next decision. Runtime observations and acceleration proposals below are historical; no acceleration retry or catalogue resumption is selected.

# National Package A: runtime, acceleration and concurrent inspection

The approximately eleven-day forecast is for the countrywide distant-analogue catalogue. National local scores and pedestrian-context fields already exist. The running catalogue evaluates 7,785,012 applicable searches: 1,298,354 local queries and 1,296,650 supported 500 m context queries, each against three provider families. All 2,112 October-model coordinates and the registered geographic/group exclusions remain in use.

This is the spatial mapping lane. The separate panorama/family campaign is unchanged. The catalogue remains an active finite Package A task; B–D and the agent heartbeat have not started.

## What costs the time

At the saved 1 January runtime snapshot, 48,480 captures and 290,700 searches were complete after 9.51 hours: 8.49 searches/second and an extrapolated 10.22 days remaining. This is a changing estimate from a capture-ID-ordered population, not a deadline guarantee.

The fixed 192-query scaling benchmark attributes approximately 70.8% of accumulated method time to exact distances in tiles crossing the 100 km exclusion boundary, 21.1% to indexed search and reranking, and the remainder to smaller exact/fallback/final operations. Boundary candidates are geographically filtered before vector access. The current implementation repeatedly gathers and compares high-dimensional rows; source and scaling evidence suggest memory/cache traffic matters, but hardware counters have not established the bottleneck.

| Numerical workers | Same 1,152-search panel, seconds |
|---|---:|
| 8 | 138.612 |
| 12 | 137.417 |
| 16 | 140.098 |
| 20 | 142.550 |
| 24 | 148.460 |

Production uses 12 busy numerical workers. The observed advantage over eight is only 0.86%; adding processes alone did not accelerate this panel. The inspected job had no CPU quota, memory-high event, OOM event or resource pause. Both GPUs were largely free before the isolated probe. No existing service or production process was stopped.

## Measured acceleration opportunity

A registered microkernel probe used eight frozen fresh-panel queries, 32,768 deterministic reference rows per channel, all 2,112 coordinates and three interleaved passes. It retained local float32 sources converted to float64 and context float64 sources. Median times below cover eight queries against the pre-gathered reference matrix.

| Channel | CPU block 2,048 | CPU block 128 | GPU transfer to device | GPU resident arithmetic and return transfer |
|---|---:|---:|---:|---:|
| Local | 3.220 s | 1.248 s | 0.148 s | 0.0176 s |
| 500 m context | 3.250 s | 1.236 s | 0.145 s | 0.0173 s |

The 128-row CPU kernel was approximately 2.6 times faster. GPU float64 arithmetic also passed: the maximum distance error was 8.55e-15 and every tested ordered top-eight ID list agreed. The GPU timings exclude source gathering and reuse an already gathered reference matrix across eight queries. They are not an observed national speedup. First-use GPU initialization also costs time.

The initial attempt failed before feature reads because it used the wrong bank-row lookup. One targeted retry corrected that lookup. Corrected logical feature reads total 1,384,998,912 bytes, including successful context-support reads initially omitted from accounting. Run-stage time was 71.33 seconds, excluding registration/startup; GPU peak allocation was 830,672,896 bytes. Actual total host peak RSS and physical disk I/O were not captured, so the 3 GiB host allowance cannot be certified from this microkernel receipt. No production code or result changed.

A separate registered full-search comparison completed three CPU passes on twelve fixed queries (the first from each of eight source/support strata and four zero-context strata), giving sixty applicable searches per pass. It includes filtering, gathering, index search and ranking, with metadata/index loading timed separately. The opening baseline took 162.10 seconds, the 128-row gather variant 47.21 seconds and the 128-row arithmetic-only variant 71.65 seconds. Both CPU variants preserved all ordered raw/diverse IDs, counts, shortfalls and candidate counts, with zero final-distance error. Independent coordinator comparison checked all 960 retained distances per variant.

The optional GPU stage then failed to import the CUDA library after FAISS loading (`cudaGetDriverEntryPointByVersion` was unresolved). The closing baseline was consequently absent. **The timing benefit remains inconclusive because cache/order drift was not bracketed.** The microkernel GPU result stands at its isolated scope; integrated GPU search is unmeasured. No third full-probe attempt, environment replacement or production transition was made. The CPU result is reusable for a narrowly scoped timing confirmation.

The first full-search attempt stopped at the coordinator's initial 35 GiB RSS guard before completing a method. Observed peak RSS was 35.84 GiB, elapsed time 58.84 seconds and nominal index-plus-vector reads 48.88 GB. This operational allowance was exceeded; it is not relabelled compliant. The unchanged loader combines approximately 22 GB of indexes with read-only score mappings, so the coordinator admitted 64 GiB RSS and a 16 GiB host-available-memory floor for the single targeted retry. Before retry, 70.57 GiB was available. Previous elapsed time and reads remain charged against the cumulative probe allowance. The retry used 54.90 GiB peak RSS and retained at least 52.46 GB host-available memory. Cumulative run-stage cost was 391.55 seconds and 305.06 GB nominal index-plus-vector reads; physical disk reads were measured separately in each receipt. No user monetary cap, scientific population change, lower-memory redesign or production restart was introduced.

## Useful work delivered concurrently

The [partial catalogue viewer](https://catalogue.landscape-signatures.com/) now reads completed, receipted shards while the writer continues. Enter an eligible capture ID, for example `1002`, and switch between local scores and 500 m context, target providers, and raw/diverse lists. It links the national context map and offers exact-capture photographs through the existing adapter. Cached-only is the default; no photographs were fetched during this implementation/review.

Independent review passed all four tests, including all sixteen queries in the first saved shard. Coordinator browser checks confirmed rendered local and context lists, while backend checks distinguished ready, pending and outside-roster IDs. The viewer exposes partial results; capture-ID order is not a representative sample for national inference. Production summaries and exhaustive coverage still await the complete catalogue.

Two economical Sol workers handled the acceleration probe and viewer, with a separate bounded Sol review. The attempted Claude Fable session could not resume because its login had expired; it supplied no new review. The failed attempt had zero incremental reported list-price cost. Previous session cost is recorded separately and is not a charge for this attempt.

## Evidence and continuation

Authoritative output root: `/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/national_network_conditioning_20261230/package_a_national_20261231/catalogue_20270101`.

- `review/runtime_diagnostic_20270101.json`: live resource/progress snapshot and phase attribution.
- `review/acceleration_audit_20270101.md`: bounded source audit.
- `acceleration_probe_20270101/{registration.json,results.json,handoff.md}`: kernel population, measurements, accounting correction and limitations.
- `search_acceleration_20270101/`: partial full-search comparison, registration, two-attempt accounting and handoff, separate from production.
- `review/acceleration_saved_result_check_20270101.json`: independent saved CPU-result equality checks; no feature replay.
- `review/partial_viewer_review_20270101.json` and `review/partial_viewer_launch_20270101.json`: independent source/fixture checks and observed launch/UI checks.
- `review/acceleration_fable_20270101/receipt.json`: unavailable Claude review, not an endorsement.

The authoritative catalogue service remains `landscape-spatial-a-catalogue-20270101.service`. The viewer now runs under the persistent `landscape-national-catalogue-viewer.service`; its original transient unit `landscape-spatial-a-catalogue-viewer-20270101.service` was stopped during remote deployment. Completed shards remain preserved. The next finite acceleration check is CPU-only timing confirmation with a closing baseline; the GPU library conflict is deferred. Any production transition still requires measured benefit and a source-bound resumable handoff. No faster national ETA is accepted from these partial timings.


## Remote access deployed, 1 January 2027

The partial catalogue is available at https://catalogue.landscape-signatures.com/ and links to https://catalogue-map.landscape-signatures.com/. A dedicated Cloudflare Tunnel proxies these two existing localhost applications; catalogue data remains on this workstation. The workstation must remain awake and connected. No production computation or scientific population changed.

The viewer and tunnel are enabled user services, `landscape-national-catalogue-viewer.service` and `landscape-national-catalogue-tunnel.service`, with automatic restart on failure. Their unit files live in `~/.config/systemd/user/`. The dedicated tunnel is `slsig-national-catalogue` (`8d7e289c-362f-4905-ac95-8837933eb981`), with configuration and credentials outside Git in `~/.cloudflared/landscape-catalogue.yml` and the referenced credential file. The existing context-map service and index tunnel remain unchanged. Only the catalogue viewer and its new tunnel were made persistent by this deployment.

Public HTTPS verification loaded capture `1002` and its eight saved local Google matches in a browser; the linked map status API also returned ready. All four existing viewer tests passed. The map link now uses HTTPS. The catalogue sends a search-engine noindex header and accepts only one concurrent exact-photo request; further photo requests receive a retry response. Photograph recovery reads existing local archives through the established adapter, which already serializes recovery and caps archive readers. The viewer is publicly reachable without login; noindex is not access control.

Deployment evidence and source hashes: `review/cloudflare_deployment_20270101.json` under the catalogue output root. To inspect or restart these two services, use `systemctl --user status` or `systemctl --user restart` with their names. Tunnel commands must specify `--config ~/.cloudflared/landscape-catalogue.yml`; the default Cloudflare configuration belongs to another tunnel.
