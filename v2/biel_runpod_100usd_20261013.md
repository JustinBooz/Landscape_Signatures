# Biel v3: prepared Runpod fit, total allocation USD 100

**Preparation only. No cloud process, upload, rental, start or restart is authorized yet** (user, October 13). This record implements the original content-and-arrangement programme with the already adopted content-preservation correction, recipe `place_v3_20261012`, registered in [Addendum 12](place_representation_experiment2_registration_20260930.md#addendum-12--recipe-v3-place_v3_20261012-registered-before-it-is-built-or-fitted-2026-10-12-1538-users-six-decisions-same-day). It does not revive the older shared-code baseline. No new extraction, atom fitting, architecture sweep or hardware benchmark.

## Launch recommendation withheld pending local learning evidence

October 13 follow-up: the user cannot afford a paid run that discovers preventable failures. The package is an engineered artifact, **not yet a justified USD 100 training recommendation**. CPU tests and two untrained real rows do not demonstrate learned content retention or establish completion cost.

Before recommending rental, use one fixed local v3 development fit and its existing inner-validation readouts to establish (1) that visible-content preservation learns, (2) that the scene decoder reconstructs content and qualified geometry without a patch shortcut, (3) that arrangement sensitivity is retained, and (4) measured training/validation/checkpoint time and peak memory. No hardware ladder or additional architecture search. Match any evidence to its exact source, clipping policy, vocabulary/coefficient count and split; the original local trainer's global clipping differs from the cloud adapter's isolated clipping, so its result is supporting evidence, not exact recipe equivalence. Any needed exact-recipe check stays local and bounded. Do not estimate v3 from the older model's H100 throughput or treat a decreasing summed loss as passing these requirements.

Claude's existing local certification is still waiting for geography, with no completed v3 development-fit or timing receipt observed during this review. Both local cards remain reserved to geography under the existing ruling; this preparation does not interrupt them. No second certification run is launched. If evidence is unavailable or fails, report that blocker before any paid start. A future launch authorization does not silently erase an unresolved technical blocker.

## Fixed model and purpose

Use the existing `eval3/model3.py`, frozen into the deployment package. Every retained native33 patch carries all 64 recorded atom coefficients and its language-aligned vector, image position and qualified geometry. There are separate 64-dimensional content and arrangement representations. Visible-content preservation supervises atom presence, activation and aligned-vector reconstruction; arrangement receives detached content. Geometry losses cannot overwrite the content pathway. Four independent full-width 64-dimensional scene slots form a 256-dimensional scene code. A decoder must reconstruct queried content and qualified geometry **from the scene code and requested position alone**. Local heads retain patch detail. Existing unaligned layer-12 part vectors provide additional part-level supervision. Teacher attention trains a separate head on detached part latents.

Order-only depth supervises order, with zero metric-depth loss. Unknown depth remains unknown. Coordinates and acquisition identity are not encoder inputs; physical camera information remains. No geographic contrastive positives/negatives. Exact sparse evidence remains accessible beside compressed outputs. Place is a supported collection of observations, not an averaged vector or location-prediction target. Human validation remains `not_run`.

This addresses the previous model's design defects. It is not yet evidence that the fitted v3 representation meets content-retention or arrangement-usefulness requirements. Those are measured from the actual fit's inner validation outputs; the full-data outer test remains sealed. Existing local v3 tests establish gradient isolation, withholding, scene-decoder access rules and exact CPU resume. No claim of learned quality follows from tests alone.

Use the registered AdamW learning rate 0.001, weight decay 0.01, batch 32, two transformer layers, four transformer heads, seed 20260930. Keep the fixed validation masks/loss samples, minimum improvement 0.001 and patience eight, with a 200-epoch safety ceiling. Financial/time limits can end the fit earlier and must be reported as budget interruption, not convergence. The cloud adapter clips content and remaining parameter groups separately at norm one: the original global clipping operation indirectly coupled the magnitude of the content update to geometry gradients despite the stop-gradient. This mechanical correction is versioned and tested; no loss weight or target is changed.

## Inputs and partitions

The recovered bundle has **278,751 admitted observations**, 178,684 train, 41,421 validation, 55,321 outer-test and 3,325 split exclusions. Original candidate identities and eligibility exclusions remain in metadata. Known sequence separation is retained; unknown sequence identity cannot certify independent trips. No layer is an independent photograph.

Source: `/media/jubooz/EXTERNAL_1/cloud_biel_full_20261005/recovered_volume_20261011/first_fit_20261005/bundle`.

Parent manifest SHA256: `0ec91e55bb26acf7d7abe948b0b815f372ee59e9e5471591da75bb58756b864c`. The original bundle is not modified. Its 531.43 GB includes archive-backed native33 arrays. Add the already built 2.292 GB unaligned part targets from `/media/jubooz/EXTERNAL_1/cloud_biel_full_20261005/v3_part_targets_full`, checking their teacher-index hash and exact row identities. Replace only source/configuration in a derived manifest. No image or source-model extraction is needed.

Frozen conda runtime: `v2_data/cloud_biel_20261005/runtime/environment.tar.gz` (8.829 GB); SHA256 `c2ee488adc6ba6bff236a33c056e29ff3ded21cf772032a21200bd4df5fb582e`. Restore to the recorded conda prefix. Do not use venv, uv or silently upgrade torch. Total transfer is about **543 GB decimal**, plus small code/receipts. Previous verified recovery and current file sizes bind inherited files locally; a new full destination SHA256 verification is mandatory. The part-target add-on is rehashed during preparation.

## One hardware choice and the whole budget

Live catalog reads on October 13 showed one Secure Cloud **H100 SXM 80 GB at USD 3.99/hour**. Use this architecture with the frozen runtime. Preferred datacenter **US-MO-1** had STANDARD network storage, a four-vCPU `cpu3g` staging pod at USD 0.16/hour, and low H100 stock. Recheck stock and quotes immediately before any authorized rental; nothing is reserved. Use template `runpod-torch-v280` / `runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404`, CUDA host 12.8 or newer.

| Allocation | Execution rule |
|---|---|
| Up to USD 5 staging | Four-vCPU CPU pod, 30 GB container; upload, hash, restore runtime and prepare training-only vocabulary. Stop/remove the staging pod before GPU rental. |
| Remaining operating allowance, stopping by estimated total USD 90 | One H100, 650 GB container disk and 650 GB STANDARD network volume. Maximum 20 hours from GPU pod creation, including startup and local staging. Earlier stop on completion/failure or the cost threshold. |
| At least USD 10 reserve | Recover and verify checkpoints; temporary inexpensive CPU access if the GPU stop closes SSH; then remove this run's resources after unique outputs are safe. Not extra model experimentation. |

Standard network storage is published at USD 0.07/GB/month and running container storage USD 0.10/GB/month ([Runpod storage types](https://docs.runpod.io/pods/storage/types)). Use conservative **USD 0.07/hour network + USD 0.10/hour GPU container** in the controller, with staging compute charged separately. Twenty H100 hours at the observed rate cost USD 79.80; twenty hours of these rounded storage rates cost USD 3.40, plus staging and earlier volume time. The cost-derived deadline overrides the 20-hour ceiling if necessary. Do not reset accounting on retry, process restart or checkpoint resume. Unrelated account spending is separate; verify available balance at launch.

The watchdog estimates costs and issues a verified stop; it is **not a provider-enforced absolute dollar limit**. API/service failure remains possible, which is why the threshold precedes USD 100 and two independently supervised watchdogs are required. Stop does not delete billable storage. Recovery and resource cleanup belong to the same budget, and require an explicit read-back of remaining run-owned resources. Never leave stopped-pod disk or a volume indefinitely.

**Timing:** no reliable v3 full-data epoch measurement exists yet. Obtain local recipe-matched timing before recommending rental. The previous model's H100 throughput is not a v3 forecast. After authorization, the first production epoch confirms destination timing while doing useful training, then projected cost is recomputed. No separate paid benchmark. Wall-clock completion also includes upload: 543 GB takes about 12 hours at sustained 100 Mbit/s or 1.2 hours at 1 Gbit/s, before overhead. Cheap CPU staging prevents that time consuming H100 rates. Convergence within USD 100 is not guaranteed; an incomplete fit retains an exact resumable checkpoint and the best completed validation checkpoint.

## Execution after explicit authorization

1. Read back the then-current account/resource state, price and stock. Resolve the watchdog API credential without putting it in code, logs, JSON bindings or packages. The connected MCP authentication is sufficient for interactive management; unattended watchdog processes need their own valid API access. Run their read-only authentication check before useful paid work. Bind every controller to one exact pod ID, creation timestamp, name, volume ID and immutable total cost/deadline record. Supervisors run independently of this chat.
2. Create only the authorized staging pod and STANDARD volume in the chosen datacenter. Start the **external** staging guard immediately from the provider's creation timestamp. Run `upload_budget_bundle.py` with its actual SSH host/port, the sealed preparation directory and the frozen runtime. It resumes rsync, checks source ownership, hashes the destination and restores conda. Prepare the full training-only vocabulary on CPU. Stop/verify/remove the staging pod. Carry staging costs and the original volume creation time forward.
3. Create one H100 attached to that volume, container disk 650 GB. Start its external guard immediately. Write the matching `guard.json` and place the key in a mode-0600 secret file outside the package. The registered guard fields and exact CLI are documented in `scripts/cloud/biel/budget_guard.py`; `--plan` is offline, default `--check` is read-only, only `--watch` stops the bound pod. Use USD 100 maximum / USD 90 operational threshold and a creation-time deadline no later than 20 hours.
4. Invoke the sealed runner, for example:

   ```bash
   python3 /workspace/biel-v3-100/package/tools/run_budget_fit.py \
     --package /workspace/biel-v3-100/package \
     --run /workspace/biel-v3-100/guard.json \
     --api-key-file /run/secrets/biel_runpod_key \
     --local /biel-local
   ```

   The runner locks the run, checks package/budget/pod identities, starts its on-pod API watchdog, checks the frozen H100 runtime, copies **archive-backed inputs** to local disk, verifies that copy and starts v3 through six bounded CPU readers (eight batches in flight). BLAS/OpenMP one thread per reader. There is no additional 447 GB dense materialization. Original masks, all atom coefficients, batches and stochastic state are retained. Do not run the old one-epoch `fit_pipeline.py`, old baseline `train_cloud.py`, or the old checkpoint against this recipe.
5. Back up fit outputs every five minutes to `/media/jubooz/Data_1/cloud_biel_v3_100_20261013/` using `checkpoint_backup.py pull --host HOST --port PORT --out PATH`. Run this through a persistent local supervisor independent of the chat; its failures must be visible. The remote helper takes stable hardlinks, excludes temporary files, and local SHA256 verification precedes replacement of the last-good files. Configure the external guard to see the backed-up completion marker, or independently poll it over SSH. Backups never extend the GPU deadline. Key/config paths must not overlap recovery files.
6. Five minutes before the financial deadline, the runner asks training to checkpoint. After convergence, failure or a budget stop, export the best completed validation state, preserve `latest.pt` and request a cloud stop. The **external** guard verifies terminal state and zero GPU hourly cost even if the on-pod process loses connectivity. If necessary, recover from the preserved volume through CPU access within the reserve. Verify every unique output locally before deleting the new pod/container/volume. Never touch unrelated resources.

No autonomous restart, epoch extension, second GPU or new experiment follows a failed run. Fix only prompt reversible setup failures within the unchanged budget and a fresh explicit authorization if a stopped pod needs restarting. Until launch is authorized these are instructions and built tools, not completed operations.

## Evidence and completion states

Local preparation lives in `v2_data/biel_runpod_100usd_20261013/`. `preparation.json`, the package manifest and `focused_check_receipt.json` separately bind data/source/config and CPU checks. Do not infer training completion from a complete feature table or package. The exported `best_model.pt` identifies the validation-selected epoch and whether the fit actually converged; `latest.pt` preserves optimization/RNG/cursors. Keep the sealed package, model vocabulary, source hashes, partition, timing/curves, individual content/scene/geometry loss terms, cost records and verified backup receipt.

The run produces a scene encoder and recoverable evidence, not yet a complete validated Biel application. Recurring-pattern analysis, independent retrieval judgments, cross-capture persistence where supported and tool integration remain subsequent deliverables. They do not justify changing the training target, reading the outer test for recipe selection, or claiming human perception was learned.
