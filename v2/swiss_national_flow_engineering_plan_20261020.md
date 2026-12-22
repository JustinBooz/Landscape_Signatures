# Swiss national geographic flow: engineering, review and training

Authoritative plan adopted 2026-10-20. Implementer: Claude's existing **Georgraphic Predictor** session `960de786-4808-4374-a5e6-33e11e1074a4`. Independent reviewer and launch gate owner: Codex. Repository: `/home/jubooz/landscape_signatures`; shared workflow: `/home/jubooz/landscape_signatures/v2_data/geographic_predictor_engineering_20261020/`. Implementation remains in the existing `geographic-predictor` worktree.

## 1. Objective, authority and completion

Build a locally tractable, PLONK-informed conditional geographic flow for an unseen individual photograph of Switzerland. Combine the archived native DINOv3-7B descriptor with the expensive national model's separate content and configuration measurements. Return alternative locations and uncertainty, then support regional landscape inquiry without changing the original image-only prediction.

The user's latest instruction approves this goal, says they stopped Claude's previous work, requests a reformulated handoff and repeated independent review/correction, and **authorizes training after the engineering is sufficiently rigorous**. Resume this same Claude session. No further conversational launch approval is required once the independent gate below passes. Claude implements and submits; Codex independently closes material findings and authorizes the exact frozen execution manifest. Neither an implementer's self-certification nor a timer opens that gate.

Target completion is **2026-10-21 16:45 UTC / 18:45 CEST**, using 2026-10-20 16:45 UTC as the recorded start of this reformulation. This is a best-effort 24-hour target for engineering, review, preparation, training, calibration, evaluation and reporting together. Do not reset the clock on retries, promise unmeasured runtime, call a capped fit converged, or weaken validity to meet it. Forecast a miss early with evidence; preserve resumable progress if the full plan cannot fit. The target is not an automatic termination deadline.

This plan supersedes the retrieval-first architecture, 109-setting search, fivefold experiment expansion, discussion-only handoff hold, and engineering-only training restriction in the earlier plan/amendments. Preserve those documents, receipts, source and costs. Their compatible scientific safeguards remain requirements here. In particular, never restart paused local-axis work, re-encode the national image corpus, spend on cloud compute, delete canonical artifacts, interrupt Biel, or silently replace the live app. Accuracy-qualified live promotion is a later distinct action; training and frozen evaluation are authorized here.

Success is a reproducible national training/evaluation result, measured local resource and new-photo costs, an isolated candidate endpoint/export, and an honest comparison with simpler controls. A sound result that fusion or flow does not help is acceptable. Engineering acceptance is not a promise of high geographic accuracy or of landscape-semantic validity.

## 2. One concrete model, not a new architecture search

Use a conditional flow on two-dimensional **EPSG:2056** coordinates with a recorded affine scale/centre. Switzerland does not require a spherical flow. PLONK supplies the conditional generative approach; this is a Swiss adaptation, not the old localizability Gaussian mixture renamed as PLONK.

The initial fixed architecture is:

- Native DINOv3-7B global CLS, 4,096 L2-normalized coordinates, through a learned 256-dimensional adapter.
- Frozen national content, 2,048 coordinates, through a separate 128-dimensional adapter.
- Frozen national configuration, 64 coordinates, through a separate 64-dimensional adapter.
- Concatenate the adapted inputs and map to a 256-dimensional image condition.
- A width-256, eight-block residual AdaLN flow trunk conditions coordinate velocity on this image condition and time. Record the exact parameter count, initialization, optimizer, precision and coordinate/schedule conventions in the executable recipe.

Adapter widths are engineering choices, not findings about landscape dimension. Branch preprocessing is fitted on allowed training rows only, with explicit centering, finite scaling and protection against amplifying near-zero variance. Do not concatenate geographic metadata, source IDs, EXIF location, filenames, selected regions or pattern geography into the condition. The branches are correlated; learn their combination rather than multiply them as independent evidence.

The global descriptor can preserve appearance cues omitted by the landscape reduction; the regional content/configuration measurements can preserve information that global pooling loses. These are hypotheses tested by the controls. Keep the frozen landscape model and its reconstruction, axes, words and pattern memberships unchanged.

**Compute the three adapters once per image**, cache the fused image condition and broadcast it over location samples. At each common solver time, reuse condition-only mappings where mathematically equivalent. Do not rerun a 4,096-dimensional image adapter for every generated location at every ODE step. Device-aware randomness, buffers, time grids, integration and exports must work on CPU and the admitted GPU; the current CPU prototype is not automatically CUDA-ready.

Pin official PLONK code to `76d46410910c9dfec9e19ed371450ebc7051cdf3` and document borrowed components and changes. The existing `/media/jubooz/DISK_1/plonk` checkout is locally modified; preserve it. Published pretrained StreetCLIP/DINOv2 conditions are not interchangeable with DINOv3. Primary probability evaluation has guidance off. Do not reproduce the global paper's training scale merely because it used that scale.

## 3. Reuse and image identity

| Asset | Exact intended role |
|---|---|
| `graph_pipeline/outputs_v2_7b/embeddings_normed.mmap` | Archived native 7B descriptor, 16,576,564 × 4,096 float16; pre-axis, already L2-normalized. This is what “raw DINO” means here. |
| `/media/jubooz/EXTERNAL_2/national_image_structure_20261014/{TILES.json,metadata.parquet,tiles/}` | Per-photo national scores and identity/support records for 16,031,413 supported photos. No substitution of capture-mean profiles. |
| `/media/jubooz/EXTERNAL_1/mlaxes_local2048_release_20261007/production/axes/9cccd25cb95570f75faa3edb8a9c27758342b907a4432e4f9a48af210dd1d475/axes.npz` | Frozen inverse transform: recover centred original content/configuration via `scores @ scene_V.T`, then split 2,048/64. Add `scene_mean` only if the registered input convention requires uncentred coordinates. Never slice rotated scores as content/configuration. |
| `graph_pipeline/outputs_v2_vitl/embeddings_normed.mmap` | Compatible 1,024-dimensional global CLS input for the lighter comparator. |
| `/media/jubooz/EXTERNAL_2/geographic_predictor_20261020/inventory/population.parquet` | Existing joined inventory; independently check identities, eligibility and counts before reuse. |
| `scripts/landscape_index/unseen.py` | Existing new-photo ViT-L/regional/profile route, requiring its own archive/query parity checks. |
| `webapp/inference_server.py`, `models/weights/dinov3_vit7b16_pretrain_lvd1689m-a955f4ea.pth`, `scripts/archive_ingestion/extract_7b_embeddings.py` | Evidence of existing native7B query/extraction implementation. Read and reuse compatible logic in new isolated code; preserve the v1 archive. |

Create `SWISS_REUSE_DESIGN.json`: bind generations, shapes, precision, normalization, exact weights/architecture/preprocessing, joins, missingness and prior exposure. Small manifests/checkpoints have SHA-256 identities; large arrays use existing verified manifests plus size/layout, shard identities and bounded content checks. Avoid repeatedly hashing entire archives during each review.

Explicitly reconcile 16,576,564 embedding rows, 16,031,413 supported photographs and the existing 14,534,615 in-country/common eligible inventory. Counts can change only through a documented verified disposition, not a silent subset. Check unique image IDs and row mappings, capture/acquisition keys, coordinates, zero/nonfinite features, support levels and missing per-photo measurements. Use the same eligible rows for paired controls; show how excluded rows change coverage.

The fused query requires **both native7B and the compatible ViT-L regional/profile path**. Do not describe this as one backbone forward or equate ViT-L CLS with regional tokens. Run the encoders sequentially if needed; cache each image's outputs by image and full recipe identity. Existing native7B checkpoint size on disk does not determine GPU footprint. Measure actual cold loading, CPU peak, VRAM peak, encoding, profile extraction and complete prediction.

Reuse the existing 192-photo ViT-L global parity receipt where source identities still match. Add native7B and full content/configuration parity using a fixed, source/support-stratified panel of at most 64 original training/development photographs, with no final labels. Bind crop, resizing, orientation, pooling, quantization, mask and solver differences; set tolerances from archive precision and their measured prediction consequences. A global-CLS parity pass is insufficient for the profile path. Missing support receives an explicitly evaluated raw7B fallback/abstention, never fabricated landscape coordinates. Performance on the common supported population does not validate the fallback on unsupported photographs: require a separately labelled bounded missing/low-support evaluation before claiming that quality; until then mark this operational fallback unqualified or abstain.

Sparse regional archives, other backbones, new dictionaries, distillation, attention stacks and new local-axis fits are outside this 24-hour core. Existing terms, pattern combinations and observed distributions supply explanatory links after prediction, not additional independent geographic observations.

## 4. Frozen comparison and two evidence regimes

Replace the old evolving benchmark with a **new version before viewing any geographic outcomes**. Preserve prior registrations and access logs, including the unread interrupted smoke. State which earlier data/results were accessed. The historical 15,513-capture confirmation, displayed uploads and earlier selected diagnostics are exposed; they cannot become a new untouched test.

Use one common supervised training geography for all four core fits, with two separate evaluations:

**A: represented-place recognition.** Independent acquisitions at places represented in training. Register the geographic proximity rule establishing represented-place eligibility before outcomes, and report its coverage rather than assuming all non-B queries qualify. Split at the strongest verified duplicate/capture/panorama/sequence/acquisition unit. Source families lacking sufficient grouping must be labelled qualified, not silently pooled as independently verified acquisitions.

**B: buffered territorial stress test.** Before outcomes, freeze the existing hash-defined fold-0 of 20 km blocks with a 5 km exclusion buffer as a single territorial reserve, subject to verifying that the retained train geography and both evaluation populations are nondegenerate. Exclude these territories and their buffers from every fitted head, adapter, normalization, training/reference set, prior, development choice and calibration set. Evaluate eligible final-track queries in the reserved territory. Use final-track queries outside reserve/buffer for A. Declare exact spatial coverage and sample counts. This is one buffered territorial stress test, not fivefold cross-validation. The same four fits can answer both questions because **all of them exclude B from training**.

If the proposed geometry produces an unusable population, submit a documented pre-outcome split revision for review rather than blindly fitting or silently moving reserve boundaries. Do not add geographically exposed “national A” fits plus five spatial refits in this window. **All Switzerland, including B and its buffer, remains valid prediction support and part of the polygon normalization.** Excluding territorial training labels must not force zero probability on the reserved territory or mask it out at inference.

The national landscape basis and pretrained representations have previous corpus exposure. B therefore assesses **new geographic-head transfer using a frozen previously exposed representation**, not completely unseen end-to-end representation learning. Frozen v1/current heads may have seen evaluation coordinates during supervised fitting; report them only with that exposure qualification, not as clean held-out comparators.

Before any supervised fit, resolve known duplicates and acquisition overlaps across fitting/evaluation/calibration. Query-time retrieval filtering cannot undo a flow's training exposure. Use verified identities/content hashes and available provenance for primary grouping; identify unresolved probable duplicates conservatively and report a clean subset plus qualified coverage. Equal coordinates can be independent observations, and CLS cosine ≥0.99 is not proof of copying. Keep those proxy exclusions as labelled sensitivities, not asserted ground truth. Freeze dispositions consistently across all methods. Do not inspect protected test predictions to choose exclusions.

Keep valid historical fit/dev/cal/final identities; do not redraw a final reserve to disguise access. Development selects checkpoints and numerical decisions. **Freeze the probability law on development before calibration**; then use calibration only for registered uncertainty/abstention adjustment. If any probability-law parameter must be fitted on calibration, split off an independent conformal/calibration subset first. Do not tune bandwidth/prior weights and claim split-conformal validity using the same calibration labels. Dependence and territorial shift limit formal guarantees; report empirical coverage and appropriate uncertainty.

Fix equal total training weight per recorded capture, with views retained as individual-photo examples, unless a pre-outcome reviewed amendment demonstrates a better target. Explicitly distinguish this target from uniform images or uniform Swiss land area. Report photo-level metrics with capture/acquisition and source-standardized sensitivities. Use source/support metadata for evaluation, not covert predictors.

## 5. Finite fits and bounded stopping

Four core models, same admissible labels, split, common query IDs and comparable stopping opportunities:

1. **Fused native7B + content + configuration flow**, the primary candidate.
2. **Native7B-only flow**, testing the added landscape measurements.
3. **ViT-L-only flow**, the lighter input comparator.
4. **Fused-input conditional Gaussian mixture**, testing whether the flow earns its cost. Register a modest fixed component count and stable covariance parameterization; record its different parameter count.

Do not wait for a full ANN product or rerun the 109-configuration retrieval grid. Preserve one already specified compatible retrieval baseline if cheap and fairly split; otherwise mark it contextual/incomplete. No new national all-pairs computation.

The core production fits train on **all allowed national training rows**, excluding the registered holdouts and unusable records, using sequential resumable feature shards and bounded shuffle. An engineering subset is not the national result. Core engineering pilots may use at most 262,144 admitted training rows and 256 development queries, at most 1,000 updates per arm and 30 minutes total fitting, for execution/numerical/timing checks. Register actual counts and outcomes access. No pilot final-reserve access.

Before submitting engineering readiness, freeze batch size, optimizer/schedule, fixed noise validation panel, checkpoint interval, maximum updates and a numerical stopping rule. An initial ceiling of 30,000 updates per flow is a planning cap, **not a convergence claim**; use measured throughput and effective row exposures to submit the actual finite recipe. Record optimizer steps, effective epochs, unique rows encountered and loss/stability curves. Checkpoint selection uses development only. Reaching a time/update cap is “budget-limited” unless the registered stopping evidence is satisfied.

Prefer a second seed for the fused/raw7B comparison if the complete budget fits. Without it, describe differences as one training realization. Profile-only, separate retrained content/configuration ablations, more folds and architectural capacity sweeps are follow-ups after evidence, not launch prerequisites. Input removal at inference is a sensitivity probe, not a retrained ablation or causal explanation.

## 6. Probability, decision and map contract

Record the coordinate transform, units and reference area measure. Default assessed law is unguided. For Switzerland-only output use a mathematically declared normalized truncation/polygon-accepted sample law; count outside-country mass and bounded rejection attempts, and handle low acceptance explicitly. Never clip samples to borders or renormalize away failures without reporting them. Conditional-on-Switzerland is not an outside-country detector.

Independently test flow direction, time schedule, multimodal sampling, boundary handling and known distributions. If reporting continuous likelihood or entropy, certify the ODE divergence, integration sign, affine Jacobian and Swiss normalizer. Flow-matching loss is not NLL. The initial evaluation can use a correctly sampled energy score with a bounded unbiased pair estimator rather than expensive full-country likelihood grids.

Use one fixed geographic point decision rule across new methods. Prefer a common sample-based expected-distance minimizer over a bounded common-size candidate set; this matches distance-error assessment and avoids comparing different approximations to a density mode. Show alternative modes separately. If a mode decoder is used instead, justify and freeze a common numerically checked search. Register seeds, samples, solver steps, candidate cap and tie breaking before final access.

Use a small development convergence panel to compare solver steps/draw counts and check decision/coverage stability, then freeze bounded production settings. Start from 256–512 draws per query and 16–32 Heun steps as engineering candidates, not established adequate settings. Avoid 131,072 draws per query and dense full-Swiss likelihood evaluation by default. Explorable high-detail maps can refine on demand with cached samples/integration, while showing resolution/support limits.

Report paired median/p90 geodesic distance errors and 1/5/10/25 km hit rates, energy score, 50/80/90/95% region coverage **and region area**, source/support slices, alternative regions, abstention/failures and denominators. Define confidence-region construction and its numerical integration before calibration. Include finite-sampling error. Use paired acquisition-group/spatial-block uncertainty, not frame bootstrap. High display resolution does not establish localization precision.

Keep calibration and final panels finite and selected by predeclared identity rules, with represented-place and territorial results separate. Default initial caps are one panel of 1,024 calibration queries outside B and its buffer, and up to 1,024 final queries for each of A and B; exact allocations, dependence groups and slice precision must be registered from availability and measured evaluation cost. B has no territorially matched calibration: applying calibration from outside B is a transfer test, with no claimed guaranteed B coverage. A broad corpus inventory is not a requirement to score every photograph for the first evaluation.

## 7. Local execution and Biel ownership

Use `baukultur_vpr`. Preserve the current Landscape Index on port 8770, v1 and all Biel sources, processes, receipts, outputs and schedule ownership.

Initial live inspection at 18:46 CEST: host 125.05 GiB RAM, 84.65 GiB available, no swap; 24 logical CPUs. Biel A/B are active and own RTX4090/RTX5090 respectively, although both currently evaluate on CPU. Both release their GPU flock during CPU evaluation and later return to GPU. **An empty GPU and free lock are not permission to use it.**

GPU admission requires the corresponding Biel lane's verified successful completion and relinquished ownership, or explicit owner release, plus process/card checks under the existing UUID lock. Failed/inactive without a successful completion receipt is not release. Retain the card lock for the full geographic CUDA process:

- A / RTX4090: `v2_data/.biel_field_gpu_GPU-bfdab0cf-4304-7dd7-249f-c0be6e58f310.lock`
- B / RTX5090: `v2_data/.biel_field_gpu_GPU-61309012-c7a0-80d7-a6cf-9e2fdc232bef.lock`

No GPU job is admitted during a Biel CPU gap. Do not change Biel's limits or send it a request to stop. When a card is actually released, use it for head fitting/query certification; when both release, independent registered arms can run in parallel if their **combined** RAM/I/O budget fits.

While Biel runs, admit one heavy geography CPU process, initially four threads with aggregate CPUQuota=400%, no visible CUDA. Permit eight threads/CPUQuota=800% only after observed spare capacity and lack of material Biel slowdown. Prefer low CPU/IO scheduling weight and one large sequential reader/writer. Parallel code work and lightweight review are allowed; no competing high-memory diagnostics.

All geography children, including concurrent arms, preparation, loaders and an optional inference worker, share **one common aggregate slice/cgroup**, not independent full budgets per service. Initial **MemoryHigh=24 GiB, MemoryMax=32 GiB**, gated startup at host MemAvailable≥64 GiB, with a maintained host reserve of 24 GiB. Admission must cover incremental measured geography peak +24 GiB reserve + forecast growth of Biel/app; the initial 64 GiB assumes 32+24+8 and must rise if observed other-job growth requires more. The shared `_gated_run.sh` only guards admission; add ongoing MemAvailable/PSI/cgroup monitoring. Under persistent pressure, checkpoint and stop only geography, verify exit and resume when safe. Register hysteresis and action latency; no indefinitely stopped process retaining locks. Plan memory headroom so the hard cgroup limit is last-resort containment, not normal OOM-based scheduling. Expand the envelope only after fresh measured headroom while preserving Biel and app peak needs.

New bulk outputs live under `/media/jubooz/EXTERNAL_2/geographic_predictor_20261020/swiss_flow/`. Initial incremental disk cap 200 GiB, EXTERNAL_2 free-space floor 100 GiB. Recheck shared growth continuously. No new large writes on DISK_4 (~49.85 GiB free) or EXTERNAL_1 (~79.69 GiB free); preserve their 40/64 GiB floors. No canonical deletion is needed. Keep intermediate reuse and eviction policies explicit; do not churn warm caches.

Train from cached descriptors, not repeated image encoding. Prepare aligned contiguous shards once if measured I/O justifies it; alternatively stream existing aligned arrays/score tiles with bounded buffers. Do not use arbitrary random national disk reads per minibatch or multiply whole caches per loader worker. The old 10,143,715-row full fit population would occupy ~117.3 GiB at 6,208 float16 inputs before metadata, but the new territorial exclusion changes counts. Measure the actual path and retained footprint before committing the copy.

The existing CPU timing probe measured ~0.081 s per training step for the 1,024-input prototype at batch1,024/eight threads; its 4,096-draw/32-step sampling cost was ~18 s on two threads. These are **specific prototype measurements**, not a forecast for fused inputs, four threads, national I/O, GPU speed or the complete job. Reuse measurements honestly and add representative missing timings.

## 8. Review, launch and execution receipts

Write `SWISS_FLOW_ACK.json` promptly with this exact plan SHA, session ID, superseded scope, accepted current stage, unchanged Biel ownership and blockers. Preserve original `task_prompt.txt` and registrations; this plan and the new bound handoff are authoritative. Provide a versioned revised registration and cost envelope before expensive work.

Submit immutable `generations/gN/` with source snapshot/commit plus dirty-source hashes, exact input/split/recipe identities, test commands/results, bounded real-data checks, usage accounting, `EXECUTION_PLAN.json`, candidate endpoint contract and failure/rollback behavior. Atomically publish `ready_for_review.json` only after the generation is complete. Never change a submitted generation; corrections create gN+1.

Minimum independent acceptance gates:

1. Correct image joins, single-photo units, archive/query parity for all admitted channels, inverse rotation and train-only preprocessing; explicit missing-feature fallback.
2. Pre-outcome split/exposure registration, verified duplicate/acquisition dispositions, territorial training exclusion, disjoint calibration use and protected final access.
3. Substantive known-answer flow/probability/decoder checks, plus bounded real-feature training, sampling and coordinate export. CPU/GPU equivalence is required for the device path actually launched; an untested GPU path stays disabled.
4. Resume equivalence for model/optimizer/RNG/data order, source/input binding, atomic publication, corrupt/stale marker refusal, bounded retries, resource admission/pressure behavior and no duplicate fit.
5. Actual new-photo encoding and profile feasibility, end-to-end cold/warm latency/memory, a bounded queue with no request-induced encoder duplication, candidate API/browser regression and preservation of the original image-only prediction when inquiry/pattern selections change.
6. A finite **complete** measured execution forecast covering waiting for resources, preparation, all registered fits, validation/stopping, calibration, final evaluation, query costs, integrity/export and retries. Missing timings are unknown, not zero. Acceptance does not require a positive accuracy gain.

Codex writes `reviews/rN/review.json` and readable findings with exact tested identities, reproduction, severity, fix and acceptance criterion. Send one corrective message per immutable generation to the same Claude session, verify consumption and review the new generation. Close material findings with tests/counterevidence; avoid cosmetic loops, repeated unchanged batteries or a demand for positive science.

Once these gates pass, Codex writes `TRAINING_AUTHORIZATION.json` binding the exact accepted generation, execution plan, source/input hashes, run IDs, allowed resources, final-access protocol and this user's authorization. Launch the registered training without asking the user again, or dispatch that exact authorized launch to the same Claude session. **Exactly one owner launches each run** using a persistent lock and atomic start receipt; inspect existing processes/checkpoints before every retry. A corrected source invalidates dependent certification and requires proportionate rereview.

Training uses all admitted national fit rows, checkpointed progress and the frozen development stopping procedure. Before final-reserve evaluation, publish model selection/checkpoints, decoder, calibration and evaluation identity freeze. Open the final panel once for the registered comparison; material evaluation repair must be logged and cannot become test-driven retuning. Deliver a report of both regimes, all failures/limits and candidate artifacts. Do not automatically refit on held-out territories or promote a live model.

## 9. Time, communication and reporting

Planning envelope: ~4 h engineering/review, up to14 h fitting and permitted replication, 4 h calibration/evaluation/export, 2 h repair/verification reserve, with overlap only when resource-safe. These are allocation targets, not measured duration guarantees. The execution forecast may allocate less training and more evaluation if measurements require it. Record prior engineering costs as sunk work separately from this request's 24-hour clock, and cumulative costs together.

If the full comparison will miss the target, report early and prioritize the fused/raw7B core, valid uncertainty/evaluation and a resumable record; mark uncompleted controls explicitly. Do not silently change population, stopping rule or claim convergence. No endless tuning after an evidenced limitation.

Maintain atomic `review_state.json`, `followup_monitor.json` and a launch/training state machine. Update actual CAMPAIGN_STATUS; accepted measured results with provenance belong in RESULTS. The heartbeat continues through independent review, authorized launch, training, evaluation and report. Stay quiet during normal progress; notify meaningful blockers, launch, major findings or completion. Pause the heartbeat after the authorized outcome is reported, or on an explicit user stop.

Sources: [PLONK paper](https://arxiv.org/html/2412.06781v1), [official PLONK implementation](https://github.com/nicolas-dufour/plonk/tree/76d46410910c9dfec9e19ed371450ebc7051cdf3), [official DINOv3](https://github.com/facebookresearch/dinov3). Repository evidence and immutable receipts govern compatibility and local feasibility.
