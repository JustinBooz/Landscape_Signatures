# National Geographic Predictor: engineering and independent review

Date: 2026-10-20  
Owner: Claude Code, existing session `960de786-4808-4374-a5e6-33e11e1074a4`, displayed as **“Georgraphic Predictor”**  
Independent reviewer: Codex, originating Landscape Index task  
Workflow records: `v2_data/geographic_predictor_engineering_20261020/`

## 1. Deliverable and authority

Build a locally tractable geographic predictor for an **unseen individual photograph**, using the national assets already computed. It must return useful alternative locations/regions, measured uncertainty, and photographic evidence, then support geographically conditioned content/configuration inquiry in the Landscape Index. It must preserve a national fallback when its first geographic hypothesis is wrong.

The user approved the direction, requested a detailed engineering handoff to the existing “Geographic predictor” chat, and then requested independent review and improvement recommendations **until the engineering is production-ready**. This authorizes implementation, bounded local engineering experiments, and repeated corrective handoffs between these two tasks. It does not authorize paid compute, a new corpus extraction campaign, pre-emption of Claude's Biel jobs, or restarting the paused local-axis campaign. Do not create another Claude session.

Produce reviewable implementation and measured engineering evidence first. Keep the currently served predictor available as the versioned fallback. A completed engineering review is permission to describe the implementation as ready for its declared production procedure; it is **not** evidence that it achieves high geographic accuracy. Promotion of an accuracy-improved model requires its frozen evaluation to support the claim. Do not launch an open-ended national fitting/search campaign or replace the live model as a side effect of engineering.

Read `v2/README.md`, `AGENTS.md`, current `v2/DECISIONS.md`, `v2/CAMPAIGN_STATUS.md`, `v2/RESULTS.md`, `v2/landscape_index_design_20261019.md`, and `v2/plonk_localizability_registration_20261012.md`. Preserve the frozen v1 site and the national landscape representation. This is **national image localization**, not the Biel field-model experiment.

## 2. What needs fixing

The existing geography layer is a useful integration baseline, not a validated precise locator for individual photographs:

- Its conditional density was fitted to **capture-mean** landscape profiles. Uploads supply a single view. Training and deployment units differ.
- The first fit used 247,512 in-Switzerland training captures from a 262,144-capture cohort. Subsequent scoring of 9.57 million captures did not train the predictor on those additional places.
- Its objective was conditional density/localizability. There is no established single-view kilometre-error benchmark for the current application.
- Its historical nominal 90% region covered about 84% of its confirmation capture means, with substantial provider differences.
- Current reference-bank neighbours illustrate similarity; they do not refine the geographic prediction.
- A finer display grid, a narrower selected region, more training epochs, or a sharper density is not itself an accuracy improvement.

The small head selected epoch 11 and stopped at epoch 16. This does not justify another large convergence campaign. First test whether compatible individual-view descriptors and retrieval use location information that the capture-mean landscape predictor misses.

Historical v1 reported median 20.3 km and 10.2/28.1/56.0/71.9% within 5/10/25/50 km on its own validation procedure. Those figures are context, not a fair head-to-head comparison: population, representation, query unit, spatial split and decoder must match. Its nominal 90% coverage was also low (68.7%). Never compare those kilometre errors with v2 density scores as if they measured the same thing.

## 3. Scientific and product boundaries

Localization consumes visual representations; it does not replace the national content/configuration model or establish landscape-signature meaning. Keep original profiles, pattern memberships, term provenance, population denominators and observed map counts unchanged.

Maintain three distinct quantities in code and UI:

1. The image-derived national geographic prediction, with alternatives and uncertainty.
2. The user's selected inquiry region, which is an explicit conditioning assumption.
3. The observed geographic distribution of comparable photographs/patterns.

A click on an area is not new image evidence. Region-conditioned neighbours must not make the selected area appear independently confirmed. Retain the original national result, disclose low reference support, and allow return to all Switzerland. Repeated structures may genuinely occur in many places; retain multimodal predictions instead of averaging distinct valleys into an implausible midpoint.

The image-only predictor must not ingest EXIF GPS, the known query coordinate, source ID, acquisition ID, file-path location cues, a manually selected area, or a selected pattern's geographic footprint as covert predictors. Coordinates of **reference** photographs are legitimate retrieval labels. Source/acquisition metadata are for splitting, weighting diagnostics and evidence disclosure. An explicitly GPS-assisted mode would be a separate product and benchmark.

## 4. Reuse inventory, identity and encoder feasibility

Start with metadata and bounded reads; do not load entire matrices or hash hundreds of gigabytes redundantly during every review.

| Asset | Location / role | Required qualification |
|---|---|---|
| Supported photo-pattern population | `/media/jubooz/EXTERNAL_2/national_image_structure_20261014/` | 16,031,413 supported photographic rows, 9,570,939 captures; validate `metadata.parquet` IDs, coordinate/source/support joins and membership identities |
| National model | `/media/jubooz/EXTERNAL_1/mlaxes_local2048_release_20261007/` | Frozen model ID `9cccd25cb95570f75faa3edb8a9c27758342b907a4432e4f9a48af210dd1d475`; never refit it in this task |
| National capture coordinates | Above, `release/places/capture_locations.parquet` | Identity join, EPSG:2056, duplicate/invalid/out-of-domain dispositions |
| Existing profile bank | `/media/jubooz/DISK_4/visual_analogue_dispersion_20261013/prepared/` | 262,144 capture means; `PREPARED.json`, `profiles.npy`, `reference.parquet`; baseline, not full-image index |
| ViT-L global descriptors | `graph_pipeline/outputs_v2_vitl/embeddings_normed.mmap` and `embeddings_normed_shape.json` | Recorded shape 16,576,564 × 1,024, float16, 33,948,803,072 bytes; 80,294 zero-norm rows; verify generation and row mapping |
| ViT-L pre-normalization source | `graph_pipeline/outputs_v2_vitl/cls_gather/cls_raw_by_7b_row.f16.mmap` | Verify extraction recipe and exact relationship to normalized archive |
| Native 7B global descriptors | `graph_pipeline/outputs_v2_7b/embeddings_normed.mmap` and shape JSON | Recorded shape 16,576,564 × 4,096, float16, 135,795,212,288 bytes; optional compatible comparator |
| Current geography experiment | `/media/jubooz/DISK_4/plonk_localizability_20261012/` | Bind `INPUTS`, `PREPARED`, `FIT_PLAN`, `MODEL_SELECTION`, `FROZEN_CHOICES`, `SUMMARY`, model and preprocessing |
| Current selected geography model | Above, `models/conditional_128/best.pt` | Historical file SHA256 `9dd0adaa36c87ba1e3df507c6a02357f80a6af68a1641eef502c3a91a09c1967`; verify rather than trust this transcription |
| Preserved v1 comparator | `bidirectional_model/checkpoints/phase6_structured/best_val_nll.pt`; `bidirectional_model/eval/deliverables/field_deliverables_phase6.json` | Different representation/corpus; compare only after encoder/input/decoder compatibility is established |
| Live consumer | `scripts/landscape_index/`; `/media/jubooz/EXTERNAL_2/landscape_index_20261019/` | Preserve delivery identities, existing uploads and API contracts |

The 16,576,564 embedding rows and 16,031,413 supported national photos are different populations. Do not assume row number equals global image ID or silently restrict every method to a different population. Produce explicit stable image/capture/acquisition/source/coordinate joins, coverage tables, duplicates and exclusions, and a common comparison population. Report additional retrieval coverage separately from same-population comparisons. Technical ineligibility such as a zero descriptor must be explicit; do not invent landscape-quality filters or exclude inconvenient sources.

The national 2,112 coordinates are rotated raw axes. Original 2,048 content and 64 configuration blocks require the registered inverse transform; do not recover blocks by slicing rotated scores.

**Check unseen-query encoding before choosing a descriptor.** The current upload path uses frozen ViT-L/DINO.txt components. Establish which output, pooling and normalization reproduce the archived global descriptor. Do not assume the regional aligned-token representation equals the global CLS vector. If an already computed output can be retained in the same forward pass, test exact compatibility on original photos across sources/crops. Bind backbone/head weights, decode/crop/resize/normalization, dimension, numerical precision and software identity.

Report cosine and relative-L2 discrepancy distributions, nearest-neighbour agreement, and the effect on geographic predictions. Predefine acceptable parity from retrieval sensitivity; one attractive example is insufficient. A previous single-image upload/archive landscape-profile check found ~0.739% relative L2 and seven changed pair memberships; it is a provisional engineering finding, not broad descriptor certification.

The current two-CPU/20 GiB app must be able to encode a real unseen query. Archived 7B features can be an offline comparator, but their existence does not make the 26 GB 7B query backbone deployable in that service. Do not ship a method whose query encoder is omitted from the resource estimate. Prioritize a compatible existing ViT-L descriptor if it is competitive.

## 5. Register the single-photo benchmark before optimization

Create an executable split/benchmark registration and machine-readable immutable identity manifest. Resolve remaining choices from the inventory, record their rationale, and freeze them before viewing comparative outcomes. Do not claim this high-level plan already fixes every statistical choice.

### Two different deployment questions

**A. Recognition at represented places:** the database may contain independently acquired photographs of the same place, but exclude the query's duplicates, capture/panorama siblings and relevant sequence/acquisition group. This measures the intended value of nationwide reference coverage.

**B. Generalization to unrepresented territories:** remove the held-out spatial blocks and registered buffers from supervised training, calibration, retrieval bank and data-derived geographic tuning. Evaluate those territories separately. Do not pass the true query region to a predictor at inference; use a fold-specific permitted bank. A point-copying retriever may have an inherent limitation here; measure it rather than concealing it.

Define block sizes/buffers relative to intended regional and kilometre claims and available coverage. A random frame split is insufficient. Keep location/acquisition independence claims at their actual level: the old geographic experiment verified acquisition grouping for Mapillary only. Unknown groups for other providers remain unknown and get qualified/separate reporting. Do not fabricate independence from a missing group ID.

### Data partitions

- Separate fit, method/parameter development, uncertainty calibration and final evaluation by the required groups/geography.
- The existing 15,513-capture confirmation set has already been read. It may be a labelled historical comparison, never a freshly sealed successor test.
- Audit access history before reserving new groups. If no genuinely untouched suitable reserve exists, say so and report development evaluation honestly. Preserve existing protected outer tests; do not repurpose them without checking their registered ownership.
- The displayed uploads `5367afaecbc24c749982e610f8fcd145` and `7162c8c68ea04e52959c5ee66f11df15` are already exposed interaction examples, not tuning targets or held-out successes. No ground-truth location has been established for the current upload.
- Group/split all views of a capture together. Audit overlapping acquisitions and near-duplicate identities across train/query/bank/calibration. Missing or uncertain duplicate coverage is a reported limitation.
- Restrict all fitted transforms, compression codebooks, normalization, candidate thresholds, clustering parameters, voting calibration and decision rules to their declared training/development portions.
- Audit supervised training exposure of **every baseline**, including the current density head and v1 head, against proposed query/group identities. A frozen baseline is not automatically held out. Exclude contaminated queries from clean paired comparisons or label that baseline noncomparable on them; do not treat its training examples as test evidence.
- The frozen national landscape basis may itself have seen images in a new downstream head test. Disclose this transductive representation exposure; do not claim an entirely unseen representation-learning experiment.

### Metrics and comparisons

Choose one primary localization metric before method selection, with secondary and reliability guardrails; a defensible initial choice is median geodesic distance, with 1/5/10/25 km hit rates and p90 error as mandatory companions. Use a fixed point decoder for every applicable method and explain if a method cannot support it. V1's UI component means and evaluation grid argmax are different decoders.

Report:

- Median/p90 distance, hit rates at 1/5/10/25 km, and top-region/shortlist recall at registered budgets.
- Nominal 50/80/90/95% region coverage, region area/sharpness, and uncertainty in both. Use union regions for multiple modes. Define boundary and integration rules.
- Proper probabilistic scores where a normalized predictive law is available; an uncalibrated retrieval similarity is not a density.
- Abstention/selective-risk curves and performance at stated coverage of queries. “High confidence” must correspond to measured error, not raw network mass or a neighbour vote count.
- Source-specific and capture-support results, plus observed-population and explicitly standardized summaries. Do not hide failures behind an aggregate or use source labels as prediction inputs.
- Separate observed scene-condition slices only where metadata/annotations support them. Never manufacture day/night, rural/urban or viewpoint labels from intuition.
- Acquisition/spatial-block uncertainty with paired comparisons on identical queries. Frame-wise bootstrap is not adequate for dependent sequences.
- Full denominators: missing image/descriptor/coordinate, unsupported/outside-Switzerland, unknown acquisition, encoding failures, abstained and evaluated.

Choose finite development panels and parameter sets with declared budgets. Require a learning/coverage comparison before extrapolating from a small bank to all images. The final reserve is evaluated once after method/decoder/calibration freeze; iterative engineering reviews use development data and synthetic tests, not repeated final-test optimization.

## 6. Build the smallest useful prediction pipeline

### Stage A: cheap, reproducible baselines

On common query identities, implement:

1. Current frozen density head on single-view landscape profiles.
2. Current landscape-profile/reference-bank retrieval, labelled with its capture-mean bank.
3. Individual-view ViT-L global-descriptor retrieval with geographically grouped candidates.
4. Compatible v1/native-7B comparisons where input equivalence and encoding feasibility permit. If infeasible, state exactly why and preserve the comparable baselines; do not fake compatibility.

Use exact, blockwise dot products on a bounded development bank/query panel as an oracle. No dense national all-pairs matrix. Record encoder cost, data reads, retrieval cost and geographic aggregation separately.

### Stage B: reusable national retrieval

Select one initial descriptor/index recipe from development evidence. Build the index once by sequential chunk/shard reads, with stable IDs, atomic per-shard completion and safe resume. Use existing descriptors; do not repeatedly decode all original images. Only add another full index when measured benefit warrants its storage/build/query cost.

ANN compression or projection is an engineering search approximation, never a replacement of native scientific geometry. Rerank a bounded candidate shortlist using original uncompressed descriptors. Measure ANN recall and final geographic-error changes against the exact oracle on representative queries; sweep a small declared search-effort ladder. Record recall and latency, not just throughput.

Separate:

- Candidate retrieval and original-space reranking.
- Deduplication/group weighting so nearby views from one panorama or acquisition do not count as independent votes.
- Geographic aggregation into competing hypotheses at declared scales.
- Probability/region calibration.

Do not equate a dense image cluster with independent support. Compare raw and acquisition-/capture-adjusted voting; any spatial-density correction changes the reference population and needs an explicit training-only definition and sensitivity report. Keep original counts/source support visible.

A region proposal can accelerate a second search, but retain a **global retrieval rescue branch**. Compare retrieval-only, head-only and combined predictions. A wrong first region must not exclude all correct matches and then appear confirmed by neighbours drawn only from that wrong region.

### Stage C: optional lightweight learned improvements

Only after baseline evidence:

- Fit a small geographic head on compatible **single-view** frozen features and existing coordinates, using group-aware sampling and held-out stopping.
- Compare a finite small architecture/regularization set; stop methods without worthwhile development gains. No arbitrary rank/capacity ladder to apparent convergence.
- Fit head/retrieval fusion, ranking and region proposal rules jointly on development groups; reserve calibration groups for the declared uncertainty/abstention adjustment. They depend on the same image and correlated data; do not multiply their outputs as independent likelihoods. Do not use calibration groups to choose another representation, ranking rule or architecture.
- Consider candidate-only local/patch verification if near-duplicate/place recognition errors show a recoverable problem. Verify archived patch access and query compatibility. Its cost must scale with shortlist size, not national corpus size.
- Do not fine-tune a large backbone, add a new extraction campaign or import a new model solely because one could potentially perform better. Those are later evidence-driven decisions.

Choose the least expensive method that meets the declared accuracy/reliability criteria. An improvement in calibration alone should be described as a reliability improvement; it is not lower localization error.

## 7. Calibrated regions and honest limits

Use separate calibration groups under the actual single-photo deployment unit. Temperature, bandwidth, abstention and confidence thresholds are selected without final-test access. Evaluate relevant provider/coverage shifts separately; calibration under one sampling regime does not guarantee another.

The current geography model is conditional on being in Switzerland. It is not an outside-country detector. For arbitrary uploads, either maintain an explicit “assuming Switzerland” contract with uncertainty/abstention, or validate a separately defined out-of-domain detector. Do not infer an outside-Switzerland probability from Swiss-normalized mass.

For a retrieval-derived density, specify kernels/normalizers, boundary treatment, area units and numerical integration. Verify probability conservation under raster refinement and crop/region display. If only ranking/empirical confidence is defensible, label it that way instead of displaying invented calibrated percentages.

Use EPSG:2056 for data joins/maps; geodesic kilometre metrics must use a verified coordinate conversion. Exact reference-photo coordinates, 1 km probability cells and a 2 km display grid are not promises of corresponding prediction accuracy.

## 8. Local tractability and execution controls

Engineering runs must be finite, measured and resumable. Do not make the user supervise each query or curate demonstrations as a substitute for validation.

Suggested code namespace: `scripts/geographic_predictor/`. Suggested new data namespace, after checking the mount and free space: `/media/jubooz/EXTERNAL_2/geographic_predictor_20261020/`. Keep workflow/review receipts in the path at the top of this plan. Preserve original archives and artifacts.

Before substantial work:

1. Inspect active jobs, mount identity, free space, host available RAM/pressure and the installed app limits. Biel currently has its own production ownership; never stop or borrow its occupied GPUs.
2. Build a bounded CPU inventory/parity/baseline stage. Use the conda `baukultur_vpr` environment. Cap process/thread/RAM consumption and enter the shared memory gate for heavy stages.
   Before its first parity/baseline batch, write `INITIAL_ENGINEERING_BUDGET.json` with concrete row/query counts, parameter combinations, threads, RAM, disk growth and wall-time ceilings based on fresh available resources. A finite engineering budget must exist before the larger forecast is available. If it is exhausted, checkpoint and revise the estimate/scope with recorded evidence; do not let plan preparation become an unbounded campaign.
3. Measure actual sequential I/O, search/build throughput, cold/warm encoding and query latency, peak resident memory, cache growth and disk output.
4. Write `EXECUTION_PLAN.json`: finite work items, rows/queries/epochs/search settings, artifact sizes, required reserves, deadlines/budgets, dependencies and recovery. Estimate **all** fit/index/calibration/evaluation/export/verification stages, distinguishing measurements from proxies/assumptions. Missing timings cannot count as zero.
5. Stop/resume safely at persisted budgets. Do not start a second index copy or repeat preprocessing because a process lost state. A checkpoint must bind the exact recipe/input/source identities.

The existing app has a 20 GiB hard memory limit and two-CPU quota, with a 24 GiB startup RAM gate. Measure whether index plus encoder plus existing map/profile caches fit together under those limits. Prefer memory-mapped/on-disk indexes or a bounded separately managed worker when needed; do not silently remove service limits. Serialize large query allocations and put limits on queued uploads.

Keep an engineering cost ledger across retries and review generations: CPU/GPU time, wall time, data read/write, disk peak, RAM peak and end-to-end p50/p95 latency. Report national build and query costs separately. No national-corpus re-encoding, no cloud bill, no deletion of canonical sources/checkpoints/Gram caches. Do not reuse old DISK_4 free-space figures.

A full national index/benchmark is a substantive production work item. Engineer and certify its procedure with bounded real data, then submit the measured execution plan for review; do not hide its launch inside a “test.” The independent review may establish production readiness without having run the final scientific benchmark. Report that boundary explicitly.

## 9. Integration contract

Preserve the current loopback app at `http://127.0.0.1:8770/`, service `landscape-index-20261019.service`, and these current modules:

- `scripts/landscape_index/geolocation.py`: frozen baseline adapter.
- `relationships.py`: content/configuration/joint reference-bank distances.
- `unseen.py`: new-image feature extraction and caching.
- `spatial.py`: exact photographic geography and adaptive display.
- `service.py`, `static/explore.js`, `geography.js`: APIs and interaction.

Add a versioned predictor adapter and independently testable inference API. Return query/feature/model/index/calibration IDs; prediction mode; ranked alternatives; stated geographic scope; uncertainty semantics; reference support; representative match IDs; timing; failures/abstentions. Bind caches to all identities and preprocessing, not only upload UUID.

The localization index can contain more photos than the current 262,144-capture analytical reference bank. Label their different roles and denominators. Expanding localization must not quietly change content/configuration distance definitions or national pattern memberships.

Test on a separate local endpoint or feature-flagged path first. Preserve deep links, upload restoration, pattern selection, area selection/clearing, stale-response cancellation, exact map counts and manual region controls. Selecting `I0038` or any pattern must not alter the image-only national prediction. Query changes must not display a previous upload's prediction. Model fallback and rollback must be operational.

Do not restart the live service during an active upload or mutate its current caches in place. Promote only an authenticated generation after review and appropriate validation; record the deployed generation and verify the actual live process loads it. Keep public language nontechnical and free of unsupported accuracy claims.

## 10. Engineering tests and independent acceptance

Tests must probe substantive failure modes rather than reproduce implementation lines.

**Identity and leakage**

- Deliberately shuffled embedding rows, wrong row counts, wrong encoder weights and stale preprocessing are detected.
- Duplicate panorama/views/acquisition IDs cannot leak into eligible benchmark neighbours.
- Spatial buffers are excluded from the intended fold's training/reference/calibration; unknown groups do not collapse into one fake known group.
- Query coordinates/source/selected area cannot enter image-only inference.

**Retrieval and geography**

- Tiny exact known-answer descriptor searches, tie handling, zero/nonfinite features, original-space reranking and group aggregation.
- ANN recall and geographic outcome comparison against independent exact blocked search.
- A wrong prior-region example is rescued by the global branch where a correct reference exists.
- Multimodal geographic examples retain separate modes; duplicate acquisition copies cannot manufacture confidence.
- Coordinate/area/unit tests, Switzerland-boundary cases and normalized probability integration; no probability claim for unnormalized scores.

**Statistics and scope**

- Train/tune/calibration/test access ledger and deterministic reproducible splits.
- Calibration tested independently from accuracy; region coverage, area and abstention denominators agree.
- Pairwise method comparisons on common valid queries, missingness explicit, group/block rather than frame-level uncertainty.
- Final-test opening is a recorded one-time event after recipe freeze. Corrections to statistical code after opening cannot masquerade as continued untouched testing.

**Operations and integration**

- Interrupt/resume equivalence and atomic publication, missing-shard refusal, tampered-file/source/receipt rejection.
- Disk-pressure and memory-bound failure, bounded retry/queue, concurrent query handling and safe fallback.
- End-to-end actual-image parity and latency including encoding, not just cached-vector lookup.
- Existing API/map/profile regression checks and a real browser round trip on the candidate endpoint.
- Checkpoint and final receipt identify the test battery actually run; a stale `done` marker alone cannot certify completion.

Codex reviews each submitted generation independently: inspect implementation, reproduce relevant checks, write small independent numerical/reference tests, and inspect real bounded artifacts. Full unchanged batteries need not be repeated without cause; new changes and failures determine targeted reruns.

Readiness has two separate gates:

1. **Engineering ready for production:** all material correctness, leakage, provenance, recovery, integration and resource-accounting findings closed; bounded real-data paths tested; complete finite execution plan; remaining limitations explicitly reported.
2. **Accuracy-qualified deployment:** the frozen production evaluation demonstrates the declared benefit and reliability, with feasible unseen-query cost. A failed improvement is a legitimate result; do not keep tuning the final test or call a prettier map a success.

Before development selection, choose the primary metric, practical improvement criterion and non-regression/calibration guardrails in the executable registration. Report effect sizes and uncertainty. Do not invent a guaranteed kilometre target or keep adding tests until a desired result appears. If existing representations fail to support useful accuracy, present that evidence and the smallest justified next step; do not expand automatically into large-model training.

## 11. Handoff, review loop and required artifacts

Immediately write `handoff_ack.json` in the workflow root, identifying this existing session, the plan path/SHA, accepted scope, current stage and any genuine blockers. Then implement. Update progress atomically and preserve immutable per-generation evidence.

Suggested required artifacts:

- `INPUT_INVENTORY.json`: model/encoder/data identities, coverage, joins, missingness, access history and protected inputs.
- `BENCHMARK_REGISTRATION.json` plus explanatory text: populations, group/spatial rules, split hashes, metrics, decoders, finite candidate choices, calibration and final-test policy.
- `ENCODER_PARITY.json`: compatible inputs, original-image checks, numerical/retrieval impact and deployed query feasibility.
- `EXECUTION_PLAN.json` and `engineering_usage.json`: bounded engineering ledger, complete measured production forecast and resource/deadline controls.
- Versioned implementation, meaningful tests, reproducible bounded real-data receipts and `engineering_report.md`.
- `ready_for_review.json`: generation, explicit state `ready`, source and input manifest hashes, exact test commands/results, artifact paths, production command preview, unresolved limitations, final-test access state and confirmation that production/live promotion have not been silently launched.

Submit sources and evidence as an immutable generation. Do not edit a bound generation after announcing it ready; produce the next generation for fixes.

Codex writes `reviews/rN/review.json` and a readable review with severity, exact reproduction, required fix and acceptance check. It sends one corrective message per review to **this same Claude session**, records delivery/consumption, waits for a new generation, and repeats. Claude should address material findings or provide specific counterevidence; no endless cosmetic refactoring is required. User authorization includes these repeated correction handoffs.

The follow-up stays quiet during normal engineering. Notify the user for a material blocker, a scope/resource decision that cannot be resolved within this task, or the independent final readiness outcome. If review establishes a genuine performance limitation rather than an engineering defect, report that limitation instead of promising eventual accuracy. Once production readiness is independently established and reported, stop the engineering-review loop. Keep production launch/evaluation and any subsequent deployment state distinct.

## 12. Design references

These support architectural options, not a promised Swiss accuracy:

- [PIGEON, CVPR 2024](https://openaccess.thecvf.com/content/CVPR2024/papers/Haas_PIGEON_Predicting_Image_Geolocations_CVPR_2024_paper.pdf): geographic candidates followed by within-region retrieval refinement. The [official repository](https://github.com/LukasHaas/PIGEON) does not provide a drop-in release of all trained weights/data/geocells.
- [Are Local Features All You Need for Cross-Domain Visual Place Recognition?, CVPR workshops 2023](https://openaccess.thecvf.com/content/CVPR2023W/IMW/html/Barbarani_Are_Local_Features_All_You_Need_for_Cross-Domain_Visual_Place_CVPRW_2023_paper.html): candidate local verification as an evidence-driven option.
- [CosPlace, CVPR 2022](https://openaccess.thecvf.com/content/CVPR2022/html/Berton_Rethinking_Visual_Geo-Localization_for_Large-Scale_Applications_CVPR_2022_paper.html): later place-specialized descriptor training only if frozen-descriptor evidence warrants it; outside the initial engineering scope.
