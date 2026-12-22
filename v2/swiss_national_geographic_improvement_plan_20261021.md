# Swiss national geographic predictor: accuracy improvement campaign

Authorized 2026-10-21. Implementer: the existing Claude task **Georgraphic Predictor**, session `960de786-4808-4374-a5e6-33e11e1074a4`, in `/home/jubooz/landscape_signatures/.claude/worktrees/geographic-predictor`. Independent reviewer and launch gate: Codex. This is national single-photograph localization, not the Biel experiment or a replacement for the landscape representation.

## 1. Authority, objective and urgency

User: “Do it. We need the most gains possible in this next training session. Give the engineering to Claude, suggest improvements on its finished engineering work when it’s ready, do this iteratively with Claude until it is ready to launch, and then launch as soon as possible.”

This authorizes engineering, bounded pilots, iterative corrective messages to the SAME session, training after independent material acceptance, development selection, separate calibration, frozen evaluation, candidate export and reporting. No second conversational launch approval is required. Use both released GPUs and available CPU resources with measured memory/I/O safeguards. No paid compute, national image re-encoding, backbone fine-tuning, paused-axis restart, alteration of Biel, or automatic live-app promotion.

The goal is the largest defensible practical accuracy improvement from the existing assets in this finite campaign. Full geographic coverage, sufficient compact-head training and retrieval refinement take priority over another large architectural search. Positive gains are not an acceptance requirement; scientific and operational validity are. Engineering completion alone does not fulfill the campaign.

Launch each independently accepted stage promptly. In particular, do not hold ready core training behind unfinished ANN or browser work that cannot change its frozen split, inputs, recipe or selection contract. Preserve the original 2026-10-21 16:45 UTC target as a useful near-term planning reference, not a new termination deadline or a claim that this follow-up was completed in the earlier experiment. Record this campaign's actual start separately. Forecast preparation, fitting, validation, index construction, calibration, final scoring and export; notify early of material delays, preserve checkpoints, and never conceal a budget stop as convergence.

New shared workflow root: `/home/jubooz/landscape_signatures/v2_data/geographic_predictor_improvement_20261021/`.
New bulk root: `/media/jubooz/EXTERNAL_2/geographic_predictor_20261021/`.
The previous workflow `/home/jubooz/landscape_signatures/v2_data/geographic_predictor_engineering_20261020/` and bulk `.../geographic_predictor_20261020/swiss_flow/` are preserved inputs. Do not overwrite their recipes, terminal checkpoints, receipts, reports, final panels or completion/automation state. Configure the new roots explicitly: existing `receipts.py` contains hard-coded old roots and must not silently direct new writes there.

## 2. What the existing evidence supports

The prior primary fused/raw heads saw 7,283,222 training photos and stopped at 30,000 updates, 4.2176 effective passes, without meeting their plateau rule. Fixed-noise validation loss improved 4.01% / 2.82% over the last 10,000 updates. Their trainer timers were 614.89 / 472.69 seconds, excluding startup and wider workflow costs. This motivates more training; it does not quantify the resulting geographic gain.

Existing eligible track pools from INPUT_INVENTORY are approximately 10,143,715 train, 1,485,808 development, 1,430,247 calibration and 1,474,845 final photographs. Restoring track-0 geography therefore offers up to 2,860,493 additional training photos before new identity dispositions. Certify actual counts rather than treating these estimates as admission receipts.

The previous represented-place result was dominated by Mapillary, with much poorer Apple/Google results. That motivates a source/coverage diagnosis, not an assumption that balancing is automatically beneficial. Prior final A/B have been opened and must remain historical. Prior landscape-representation exposure exists even on track 3; the next reserve is a new sealed **geographic-predictor** evaluation, never globally untouched imagery.

## 3. Population, geographic coverage and fresh evaluation

Preserve the existing group-based tracks. Remove the old territorial block and buffer exclusion from eligible track-0 fitting/reference construction. Do not introduce another territorial training hole. Retain the full Swiss polygon as prediction support and preserve existing source/support/finite-feature eligibility unless a separately reviewed coverage extension is justified.

Reuse `/media/jubooz/EXTERNAL_2/geographic_predictor_20261020/inventory/population.parquet` (recorded SHA256 `00e342e3699651369426c04fa475bc438c38cd80648eb19fedc6430c28ef12df`). The 16,031,413 supported metadata rows and 16,576,564 embedding rows are different spaces: assign `meta_row` before filtering and use `global_index` for backbone rows. Preserve per-photo profiles and inverse rotation, not capture means or sliced rotated scores. Reconcile all eligible, excluded, missing, zero and nonfinite rows once in a resumable join.

Freeze concrete membership, seeds, duplicate/group closures and exposure accounting before training or development prediction. Default panel sizes, selected by deterministic hashes before outcomes:

- Fixed-noise stopping validation: 8,192 track-1 photographs, group-disjoint from geographic development panels.
- Geographic stopping panel: 1,024 track-1 photographs, with a registered source/geography stratification and explicit weights; disjoint groups from the larger selection panel.
- Model/decoder/retrieval development: 2,048 natural-distribution track-1 photographs, with separate source top-ups to at least 256 per family when eligible independent groups permit.
- Fresh calibration: 4,096 track-2 photographs, plus source top-ups only if source-conditional procedures are registered.
- Fresh final: 4,096 natural-distribution track-3 photographs, plus separate source top-ups to at least 512 per family when feasible. Report the natural panel and top-ups separately; do not mix top-ups into a population median. No proximity-to-training threshold on final eligibility. Report distance to nearest training capture as a descriptive slice.

These are requested sample counts, not promised independent-group counts. Deterministic replacement/shortfall rules must precede outcomes; report group counts and effective sizes. Preserve each acquisition/duplicate component within one role and within one development subpanel. Whole-group assignment precedes photo selection. Keep existing protected outer cohorts, exposed historical confirmation and mapped displayed uploads excluded as appropriate.

Audit all prior training, pilots, validation, calibration, final A/B, upload/parity engineering and retrieval exposures. The new final excludes the group/capture/verified-duplicate closure of all previously opened predictor evaluation, calibration and engineering examples. Existing development examples may remain development. Original A/B stay excluded from the new test and from fitting/reference construction; restoring their surrounding geography does not authorize training on those exact protected observations.

Resolve verified duplicate/capture/panorama/sequence/acquisition overlap BEFORE fitting and indexing. Reuse old verified components/dispositions; sentinel `-1` or empty IDs must not connect unrelated images. Candidate similarity and coordinate proximity are screening heuristics, never verified identity. Use sequential bounded descriptor candidate screening and targeted exact byte/decoded-pixel checks, not corpus-wide image decoding or all-pairs comparison. Unresolved candidates cannot silently enter a strict held-out claim. Unknown acquisition groups remain explicitly qualified, with a strict verified-acquisition subset reported separately; do not manufacture sequence identity for Apple/Google/Flickr/Commons.

If warm-starting, a new held-out group that intersects ANY parent checkpoint's supervised training or adaptation exposure is ineligible even if removed from new training. Prefer the next deterministic unused candidate; if exposure cannot be bounded, initialize that comparison from scratch. Representation pretraining/landscape exposure is separately disclosed.

## 4. Finite high-value fit matrix

Preserve frozen DINOv3-7B, national content/configuration and exact query/archive parity. No corpus encoding or new axis model. All fits use every admitted national training row, preserving positive weight and reporting complete epochs; pilots do not substitute for production.

| ID | Change | Role |
|---|---|---|
| N1 | Raw native7B, existing compact architecture, national coverage, longer training | Essential practical baseline |
| N2 | Fused native7B + content + configuration, otherwise matched to N1 | Main proposed predictor |
| N3 | N2 plus one preregistered softened source/geography weighting | Coverage/source alternative |
| N4 | N2 plus wider conditioning, otherwise unchanged | Test information lost by input compression |
| N5 | Independent training realization of the selected fused recipe | Replication, not a better-seed selection |
| N6 | Independent training realization of N1 | Matched raw replication |

Do not repeat the old ViT-L/mixture arms or form a Cartesian grid. At most one additional combined weighting+width arm may be admitted before final access if both single changes help on development and a measured forecast supports it; bind the reason and exact recipe first. Do not add further unrelated architectures or tune against the new final.

For N4, default native adapter 256→512, content 128→256, configuration 64 unchanged, image condition 256→512; retain the width-256 eight-block flow trunk. Report parameters and measured cost. This is a hypothesis, not established lost information.

N3 retains inverse-view-count capture weighting. Build source and 20 km populated-cell capture counts from training only; default additional multiplier is the product of square-root inverse-frequency factors, each capped to [0.5, 2], globally normalized to preserve total capture weight. Register exact count reference, missing-source handling and effective sample size before outcomes. Never normalize a different target independently within each minibatch. Report source/cell exposure and rare/common-region trade-offs; source/geographic metadata are NOT query inputs.

Use a new fit lineage. Existing terminal checkpoints intentionally refuse continuation and bind max_updates into their cosine schedule. Do not edit a terminal status or increase a cap in an old run directory. N1/N2 may initialize from their accepted prior best EMA weights with a declared new optimizer/schedule and fixed inherited training-only branch normalization, if the exposure audit passes. N3 shares N2 initialization. N4 can use a certified function-preserving widening or train from scratch with that difference declared; no silent partial state loading. Any changed normalization on warm starts must have an exact compensating transformation or an explicit new fit. Preserve parent and child source/data/optimizer/randomness identities. Independent-seed runs are either fresh initializations or explicitly qualified repeated continuation runs; do not call them independent from-scratch fits if they inherit the same parent.

Initial ceiling: 120,000 new updates per fit, with at least four complete admitted-row passes before a geographic plateau stop (unless numerical/resource failure). Check the epoch count against actual membership. Record a coherent warmup and learning-rate schedule in the executable recipe. Evaluate geographic stopping every 10,000 updates after the first complete epoch, using fixed queries/seeds and a bounded numerically checked sampling setting; keep flow loss as a diagnostic, not the only accuracy criterion.

Before outcomes, register one primary selection rule: maximize natural-panel 5 km hit rate, with source-macro 5 km hit no worse by more than 2 percentage points and natural-panel p90 error no worse by more than 10% than N1. Break differences within 1 percentage point by lower mean log(1+error_km), then simpler/faster inference. Report 1/10/25 km hits and all source outcomes regardless. These tolerances are operating choices, not scientific equivalence tests; provide paired group/block uncertainty. Stopping-panel stagnation requires four successive scheduled checks without >=1 percentage point hit5 or >=1% mean-log-error improvement, after the minimum coverage rule. Preserve the best task-metric checkpoint as well as minimum flow-loss checkpoint; final selection uses the separate larger development panel.

If a core fit is still improving at 120,000 updates, do not announce convergence or silently stop useful work solely because that old planning number was reached. A prespecified extension up to 240,000 updates is within this campaign, contingent on a bound continuation schedule, development evidence, fresh resources and a measured finite forecast. Root can authorize that stage without asking the user again. Beyond that, report evidence and a justified next step instead of an unbounded loop. Never enlarge the budget to chase a positive final result.

## 5. Low-cost inference improvements

The current point rule minimizes expected distance across generated locations; it need not maximize the chance of a nearby answer. On cached unguided development samples compare exactly three rules: existing expected-distance point, dominant-mode point, and support-valid candidate maximizing mass within 5 km. Bound candidate count; use independent draw halves for proposing/scoring where needed. Select with the rule above and report numerical variability. This is inference optimization, not retraining.

Then test one modest classifier-free guidance strength, `omega=1`, versus unguided on the selected point rule only. Current heads already have 10% condition dropout, but `SwissFlow.sample` needs an actual device-safe implementation, cached conditional/unconditional adapters, and known-answer checks. PLONK equation: `(1+omega)*v_cond - omega*v_uncond`; omega0 must reproduce the accepted path. Do not multiply correlated evidence or label a guided score as a calibrated likelihood.

Keep the evaluated uncertainty law unguided unless a different law is separately selected on development and frozen before calibration. If point guidance and uncertainty law differ, state their distinct roles. Reuse numerically adequate 2,048-draw/16-step settings only after a proportionate check on the changed models, with the old high-resolution oracle as a method reference; do not repeat the entire unchanged numerical battery or turn a finer display mesh into an accuracy claim.

Primary source: PLONK, https://arxiv.org/html/2412.06781v1, sections 3.3/4 and appendix; preserve pinned official code `76d46410910c9dfec9e19ed371450ebc7051cdf3`. Guidance changes point precision/distribution trade-offs, and the paper reports fine-resolution strengths of retrieval. Neither establishes an improvement for this Swiss model without the paired development test.

## 6. Native7B retrieval and combination

Build one resumable national localization index from admitted track-0 native7B descriptors, with exact global-index/capture/group/coordinate joins. The analytical 262,144-reference bank is a different population and may include test tracks; do not reuse it as an allegedly clean localization bank.

Default engineering candidate: train-only PCA256 for search compression, IVF-PQ64 (8-bit codes), original 4,096-dimensional cosine reranking of a bounded shortlist up to 2,000. Register normalization and distance semantics. Train compression/codebooks on a fixed geographically/source-spread training sample of at most 100,000 rows. Measure a small probe ladder (16/64/128) on a bounded engineering bank and select the cheapest adequate recall setting. A raw-space alternative or a ViT-L candidate stage is permissible only if measured build/recall/cost evidence justifies the change before full construction. No broad ANN grid.

Construction is sequential/chunked with immutable shard markers, atomic publication and restart equivalence. Never materialize the full native7B matrix in RAM. Existing `ann_engineering.py` is a ViT-L 1/16-bank prototype and does materialize X; adapt its methods, not its production assumptions. Use a separate FAISS process from torch because of the recorded runtime conflict. Sort IDs before original-space disk reads. Retain per-card UUID locks for any FAISS CUDA lifetime too.

Certify approximate recall and actual geographic error against an independent exact oracle on a bounded training bank and fixed development queries. Include production-index exact checks for a small number of development queries using streamed matrix products. Measure post-exclusion recall so adjacent frames do not inflate success. Failure triggers a bounded larger shortlist/probe adjustment or an honest unqualified branch, not a false exact label.

Always retrieve nationally, even when the flow strongly prefers a region. Aggregate votes by capture/acquisition, preserving ambiguity and avoiding repeated adjacent-frame dominance. Compare retrieval alone, selected flow alone and one finite fusion family. Default fusion is an arithmetic mixture of separately normalized Swiss flow and retrieval spatial laws with weights {0, 0.25, 0.5, 0.75, 1}; fit/select on development only. Preserve equal-vote vs sampling-density sensitivity, bounded kernel support/tail behavior and all alternatives. Never multiply the two laws as independent likelihoods. If a ranking-only integration is used instead, label it as such and calibrate a compatible region/abstention procedure rather than invent probabilities.

Frozen raw descriptor compression and retrieved visual similarity serve localization; regional selection or pattern selection must not alter the original national image-only prediction, landscape profiles or memberships. Show source/support/reference evidence on candidate results.

## 7. Selection, calibration and one final access

New registration must name every candidate, primary metric, tie rule, stopping rule, fixed sampling seeds and finite search budget before results. Use development for architecture/weighting/checkpoint/decoder/guidance/retrieval/fusion selection. Do not use calibration labels for those choices. Evaluate natural-source prevalence and source-standardized diagnostics separately, including Flickr/Commons where sample size supports it, support bins, nearest-training distance and verified acquisition status.

Once selected, freeze checkpoints, input preprocessing, full reference/index identity, decoder, guidance and law. Calibrate the chosen predictive region/abstention recipe on the new track-2 panel. Specify support-normalized density or honest ranking semantics, exact Swiss boundary behavior, and coverage WITH area at 50/80/90/95%. Calibration is conditional on its population assumptions, not a universal guarantee. Conditional-on-Switzerland is not an outside-country detector.

Freeze the complete comparison before opening final labels or final predictions for selection. Default final comparators: old frozen fused and raw heads (paired historical baselines on the NEW panel), new N1, selected fused procedure including preregistered replication handling, retrieval alone, selected hybrid. No choosing the better seed. If an equal-weight two-seed mixture is considered, choose it on development and list it explicitly in the final manifest. Limit final arms to this finite scientifically justified list; report remaining fit diagnostics on development.

Open the new sealed predictor final ONCE for the registered comparison. Report absolute and paired median/p90, 1/5/10/25 km hits, region coverage AND area, failures/abstention and all denominators, acquisition/group and spatial-block intervals, source/support slices, query costs and model lineage. Unknown groups and prior representation exposure remain qualifications. No final-test tuning or relabeling an improvement observed during development as confirmation.

## 8. Resources and execution accounting

Both Biel lanes and finalization were verified complete in the previous campaign. Still inspect fresh ownership, processes, units, RAM/PSI, cgroups and disks before each heavy stage. Use conda `baukultur_vpr`, both RTX5090/4090 and available 24 CPU cores. No obsolete four-core/32GiB limits. The aggregate geography slice currently has unlimited CPU/MemoryHigh and MemoryMax84GiB, with ~111GiB host MemAvailable at 06:32 UTC. Treat 84GiB as a backstop; admit by measured incremental unreclaimable memory plus 24GiB host reserve and other-job growth, not by clean cache charges alone. Retain continuous pressure monitoring, cooperative geography-only checkpoints/exits and bounded retries. Never rely on OOM as normal stopping or leave a stopped lock holder.

Hold UUID locks for each CUDA lifetime and recheck card ownership/VRAM under lock:
`v2_data/.biel_field_gpu_GPU-61309012-c7a0-80d7-a6cf-9e2fdc232bef.lock` (5090),
`v2_data/.biel_field_gpu_GPU-bfdab0cf-4304-7dd7-249f-c0be6e58f310.lock` (4090).

New bulk storage allowance initially 300GiB on EXTERNAL_2 (fresh free ~761GiB); preserve >=100GiB free. Reuse immutable shards where membership/layout permits or rebuild only needed partitions, while never mutating old data. Avoid duplicate full raw arrays. Preserve DISK_4>=40GiB and EXTERNAL_1>=64GiB; no new large writes there. Any measured expansion is recorded and admitted against fresh reserves.

Before expensive work, write budgets and a complete finite execution forecast with measured representative training, validation, preparation, PCA/index, rerank, calibration/final, query encoding, export/integrity and retry costs. Unknown timing is unknown, not zero. Initial engineering pilots: <=262,144 training-bank rows, <=1,024 training updates per tested arm, <=128 exact-oracle queries, <=30 total GPU-assigned minutes; real query parity uses preserved eligible train/dev photos. Extend an engineering bound only with a concrete reason and root review, not by quietly converting the pilot to production.

Cumulative accounting includes old costs by reference and all new attempts, failures, I/O and waiting. Distinguish trainer elapsed, GPU-assigned process elapsed, actual GPU busy time and wall-clock campaign time. Model encoder size/VRAM and concurrent end-to-end query memory must remain measured. Keep frontend two-CPU/20GiB feasibility and explicitly separate 7B worker allocation; test uncached/cached, concurrent queue, cancellation, timeout, malformed input, stale identity and rollback paths proportionately.

## 9. Engineering submissions, independent review and immediate staged launch

Write `ACK.json` naming this exact plan hash and scope, then `progress.json`, `INITIAL_BUDGET.json`, `REGISTRATION.json`, `INPUTS.json`, `EXECUTION_PLAN.json` and immutable `generations/gN/` source/receipt snapshots under the NEW workflow. `ready_for_review.json` must name the accepted stage scope and immutable generation, never just assert readiness. Do not change the old experiment's ready or completion files.

Stage C (core training) review covers membership/exposure/identity, all scientific train/stop/selection code required for that stage, finite fit matrix, normalization, whole-epoch coverage/weights, deterministic resume, new-lineage initialization, nonfinite pre-update failure, terminal status, budget extension, exact resource admission and cleanup. Include independent known-answer and small real-artifact checks. Submit this as soon as ready. Stage R covers retrieval/reference/fusion correctness and operational cost. Stage E covers calibrated/frozen scoring and candidate integration. Already certified unchanged sources/tests may be reused by identity with a proportionate delta review; no cosmetic repeat loops.

Root writes `reviews/rN/{review.json,findings.md}` with tested identities, reproduction, severity, fixes and closure criteria; sends one corrective handoff per submitted generation to this same session and checks actual consumption. Material correctness, leakage, integrity, safety or reliability findings block their dependent stage. Positive scientific results and cosmetic issues do not gate engineering acceptance.

After independent stage acceptance root writes a hash-bound `AUTHORIZATION_<stage>.json` naming source/input/split/execution identities, run IDs, resources and this user authorization. Claude is the SOLE production launcher, with a persistent run lock, atomic start receipt and existing checkpoint/process inspection before retries. Root dispatches the exact authorization once. No production fit starts merely because the implementer self-certifies. Conversely, launch accepted C immediately while independent R/E engineering continues on compatible resources. Later source changes need delta review and must not alter already running bound code.

Keep `review_state.json` and `followup_monitor.json` atomic. The existing review heartbeat resumes for this new workflow through training, selection, calibration, frozen evaluation, export and reporting. Notify only material blockers, accepted launch, major findings, required user action or completion; keep ordinary progress quiet. Pause only after the authorized outcome is independently reported or explicit user stop. Update actual main-repository CAMPAIGN_STATUS/RESULTS with qualified evidence; preserve the existing app, v1 archive, national landscape model, original experiment and all unrelated work.
