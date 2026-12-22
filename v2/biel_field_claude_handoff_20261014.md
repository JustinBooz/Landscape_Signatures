# Claude engineering handoff: Biel field

User request,14 October2026: “can you hand this off to claude efficiently to engineer the code?”

**Deliver code and verification for the subsequent Biel training stage.** Scope is the existing15km Biel square. The user wants one spatial, visual, geographic and conceptual representation, with jointly learned connections and preserved observation detail. The national model is explicitly outside this work.

## Read first, then build

1. `v2/biel_field_training_design_20261014.md`: the proposed objective, architecture, losses, comparisons and sequence. This is the scientific starting point, not an already qualified implementation.
2. `AGENTS.md`, `v2/README.md`, and the latest Biel entries in DECISIONS/CAMPAIGN_STATUS. Current user rulings override stale historical website wording in CLAUDE.md.
3. The source map below. Read older registrations only where a particular reused function requires them. Do not reconstruct the entire campaign history or repeat national-model research.

First acknowledge ownership in `v2_data/biel_field_engineering_20261014/handoff_ack.json` with your session id, time, intended code paths and observed active resources. If another agent already owns this exact engineering generation, coordinate instead of duplicating it. Proceed through implementation and meaningful checks; an acknowledgment or another plan is not the deliverable.

## Existing assets: reuse, do not recreate

All relative paths resolve under `/home/jubooz/landscape_signatures`.

| Asset | Exact location / interface |
| --- | --- |
| Frozen completed v3 run | `v2_data/biel_full_local_20261013_r2/` |
| Selected epoch53 export | `fit/full_model.pt` within that root; SHA256 `fcb413cecbf4c929a00a567ba0d6865435e10dd2b36573109c631bdf4004c622` |
| Source/configuration bindings | `source_manifest.json`, `launch_decision.json`, `fit/binding.json`, `completion_verification.json` |
| Canonical bundle | `/media/jubooz/EXTERNAL_1/cloud_biel_full_20261005/recovered_volume_20261011/first_fit_20261005/bundle` (also in `fit/binding.json`) |
| Observation, split and coordinate join | Bundle `metadata/partition.parquet`: `observation_id`, `student_row_id`, `global_index`, `native_global_index`, `camera_e`, `camera_n`, capture/view/sequence groups, block, split |
| Frozen model and losses | Run `source/place_model/eval3/model3.py`: `PlaceEncoder3`, `parts`, `pair_logits`, `decode_scene`, `losses3` |
| Model construction / trainer reference | Run `source/place_model/eval3/train3.py`: `build_model`; exact resume logic and fixed validation RNG |
| Native33/all64 collation | Run `source/place_model/eval3/data3.py`; `source/place_model/train.py`: `batch_tensors` (not a nonexistent `batch`) |
| Archive-backed tensor access | `scripts/cloud/biel/tensor_store.py`, `process_v3_reader.py`, `train_v3_cloud.py`, `train_v3_local.py`; frozen copies under run `tools/` |
| Tensor/part relation adapter | Run `tools/teacher_adapter.py`: `one_tensors` |
| Frozen-model assessment | `v2_data/biel_full_assessment_20261014/summary.json`, `verification.json` |
| Working local inspector | `scripts/biel_inspector/`, `webapp_v2/biel-inspector/`; `worker.py` and `verify_run.py` show safe model loading and real inference |
| Inspector evidence | `v2_data/biel_inspector/engineering/`; two known-training-image runs, not unseen scientific evidence |
| Earlier patterns / word code | `graph_pipeline/attention_lane/place_model/eval2/{patterns2,relations}.py`, `graph_pipeline/attention_lane/scene_graph_words.py`; reusable ideas, not full-v3 results |

The completed model stopped after61epochs by patience8; its full fit and monitor are closed.178,684 train /41,421 validation /55,321 sealed outer-test rows. Training and validation metadata have finite coordinates throughout. IDs from different generations are not interchangeable. Source paths in the frozen run are immutable. Existing word `vocab_atoms` means an atom-index map, not a linguistic vocabulary.

## Implementation boundaries and outputs

Prefer new code under `graph_pipeline/attention_lane/biel_field/`, commands/tests under `scripts/biel_field/`, an explicit configuration under `config/`, and gitignored output under `v2_data/biel_field_engineering_20261014/`. Adapt directory choices if existing conventions warrant it; report exact owned paths. Preserve unrelated uncommitted work. Do not commit, publish or deploy as part of this handoff.

Build these stages with independent entry points and resumable dependency-bound receipts:

`inventory → cache (optional, explicit size) → certify → benchmark → fit → evaluate → export`

- **Data contract:** split-enforced row reader, identity and coordinate joins, capture-balanced weights with explicit treatment of unknown/weak capture IDs, availability/reliability masks, training-only statistics, vocabulary/caption/correspondence inventory. Use original teacher tensors; no new image extraction. Do not materialize all native patches or a dense all-pairs matrix in RAM. No full-population latent cache without a measured size/I/O justification.
- **Shared model:** frozen v3 foundation initially; trainable relational aggregation/adapters, visual/relational decoders, language interface and geographic conditional density in the same scene coordinates. Image-route API must reject/ignore GPS by construction; only the field route consumes coordinates. Geographic and language losses must be able to update the new shared adapter. Original protected content remains frozen initially.
- **Objective:** reliability-aware visual/relational retention; geographic distribution, not nearest-GPS positives; aligned-feature language distillation and optional verified paired-text alignment; optional established-correspondence term. Missing text or correspondence produces a truthful unavailable status, not fabricated targets or a stop to independent engineering.
- **Controls:** unchanged v3 with separately fitted heads; joint-model geography detached from image adapters; no-geography and no-language configurations; unconditional and single-Gaussian geographic baselines. Make controls share identities, weighting, target availability and numerical budget.
- **Training:** deterministic seeded masks/sampling where required, checkpoint model/optimizer/RNG/data cursor/validation accumulators, atomic state, binding refusal on changed data/code/config, resumable clean interruption. Signal handling belongs to this new worker only. The existing inspector or old fit must not be stopped.
- **Evaluation/export:** per-task scores, support and residuals, frozen-source/recipe hashes, actual read identities, finite-state checks, spatial/capture grouping, language provenance, clear distinction between engineering and empirical validation. Expose photo, location and supported-text inference APIs; unsupported modes return structured unavailable responses. UI integration can follow real qualified outputs; do not present random heads as learned results.

## Issues to resolve explicitly in code

1. Conditional density can collapse/rescale a jointly learned embedding. Bound variances and enforce visual/relational retention; test gradients and decoder dependence. **Do not compare likelihood numbers across arbitrarily rescaled/different learned latent targets as evidence of improvement.** Evaluate geographic benefit in a common frozen target/measurement space, alongside calibrated within-model density diagnostics.
2. “Unified” must be tested: geographical/linguistic gradients reach the new shared representation, visual reconstruction genuinely uses it, and nuisance/observation-detail paths cannot carry every target around it. Conversely, language must not erase visually meaningful dimensions it cannot name.
3. A caption term is not a patch label; absence from a caption is not a negative. No invented prompts/names. Existing DINO.txt agreement is teacher retention. Audit actual Biel paired-text coverage before claiming independent concept learning.
4. A recorded location is the camera position, not every object's world coordinate. Multiple views per capture and adjacent frames do not supply independent geographic evidence. Co-location alone is not correspondence. Keep train/validation/test and capture joins explicit.
5. New architecture/scale/loss defaults must be configurable and recorded as engineering choices, not user-adopted empirical truths. Write a resolved recipe with target definitions/normalization before a real fit. If you discover an incoherent scientific requirement, explain the exact issue and a concrete repair; do not silently substitute an easier objective.

## Necessary verification and scope of execution

Engineering is authorized: code, read-only inventory, synthetic known-answer tests and bounded real-training-row integration checks. Do not launch the new full production fit or a substantive model-selection campaign from this handoff. Deliver the runnable commands, measured small-run resource needs and remaining scientific/configuration choices first. This does not reopen any old fit, repeated benchmark, national lane or outer test.

Required checks, proportionate to this new learning system:

- Exact metadata/tensor identity; forbidden-split read refusal; hash mismatch refusal; no train/test normalization leakage.
- Known synthetic field with several configurations at one location, distant analogues, sharp boundaries and capture imbalance; distinguish recovery from simple spatial smoothing.
- Pair direction/class semantics; missing/unsupported relation masks; withheld targets cannot leak through derived features.
- Correct per-capture weight totals and unknown-capture reporting.
- Joint gradients versus detached-head control; unchanged original content weights; density variance bounds and finite gradients; shared-code intervention changes decoder output.
- Interrupted versus uninterrupted training equivalence, including partial final validation batch and next epoch.
- One bounded real-row forward/backward/export/reload check on authorized training rows, preserving original native33/all64 inputs; finite state and reproducible outputs. Persist actual row IDs and zero outer-test reads.
- Common-space metrics and truthful text/correspondence unavailability. Independently reproduce at least the core reported numerical scores from saved predictions.

Use `/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python`; no `.venv` or new environment. The inspector's separate `attention_pass` conda runtime is for original photo teachers and should not be needed for cached-tensor engineering. Heavy checks enter `scripts/one_off/_gated_run.sh` with measured RAM plus headroom; the memory gate does not grant GPU ownership. Inspect actual processes on both cards. Use an available explicitly owned slot, favoring5090 UUID `GPU-61309012-c7a0-80d7-a6cf-9e2fdc232bef`; avoid collision with on-demand inspector inference. Do not kill/restart unrelated jobs or alter paused geography. No Runpod/cloud rental/upload/paid compute.

## Finish with a reviewable engineering receipt

Write `engineering_report.md` plus `engineering_receipt.json` under the new output root: code paths/hashes, resolved recipe, tests and failures, measured CPU/GPU/RAM/I/O, input joins/read ledger, command to resume/reproduce, whether each stage is built/certified/run, outstanding blockers and production launch command. Record the actual owner/session and update CAMPAIGN_STATUS succinctly without replacing another lane's entries. Accepted numerical evidence belongs in RESULTS; hypothetical scientific gains do not.

Return a concise summary linking that report. No new training result, named landscape pattern, geographic field or human conceptual validity is claimed merely because the software passes its battery.
