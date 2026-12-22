# Biel field improvement engineering handoff

User request, 16 October 2026: “Ok can you brief and hand this off to Claude for engineering in the ‘Biel Study’ chat”. Recipient: existing Claude Code session `5822eb67-07bf-401f-a77e-540341b85fa4`, titled **Biel Study**.

Implement and certify the next geographic-learning comparison using the completed Biel campaign. The objective remains a connected visual, within-image spatial, geographic and conceptual representation of the existing 15 km Biel pilot, preserving fine detail, unusual configurations and alternative views. Deliver code and verification, not another proposal alone.

## Ownership and execution scope

Own new generation `v2_data/biel_field_engineering_20261016/`. First write `handoff_ack.json` with session identity, brief hash, intended files, observed resources and execution scope. Check for an existing owner or partial work before starting. Preserve previous generations and unrelated changes.

Engineering is authorized: implementation, synthetic known-answer tests and bounded local real-row integration/recovery checks. Build runnable commands for the later readout comparison and joint development experiment; do not automatically execute a substantive selection sweep, full cache extraction or new production campaign. Keep the outer test sealed. No national integration, new teacher extraction, cloud upload/rental, paid compute, public deployment or unrelated job intervention. Do not stop the inspector or restart paused geography. Use the existing conda environment, memory gate and GPU ownership mechanism; previous card idleness is not current ownership evidence.

## Read and reuse

1. `AGENTS.md`, `v2/README.md`, latest Biel entries in DECISIONS, CAMPAIGN_STATUS and RESULTS.
2. `v2/FUTURE_WORK.md`, section “Biel 15 km visual, spatial, geographic and conceptual field”, especially the 16 October proposal.
3. `v2/biel_field_training_design_20261014.md` and `v2/biel_field_development_selection_plan_20261014.md` for intent, identities and existing folds. This brief specifies new engineering without rewriting the completed experiment.
4. `graph_pipeline/attention_lane/biel_field/{model,train,evaluate}.py`, the other package interfaces, `scripts/biel_field/` and certified tests. Preserve the r3 metric, masking, comparator-clipping and exact-resume repairs.

Relative paths resolve under `/home/jubooz/landscape_signatures`. Use `/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python`.

| Asset | Location |
| --- | --- |
| Completed campaign | `v2_data/biel_field_campaign_20261015/` |
| Models and bindings | `fits/prod_{geo_detached,joint,no_language_distillation,frozen_v3_heads}/` under that root |
| Measurements | `evaluation/<run>/{scores,reproduce}.json` and saved predictions |
| Exports | `export/<run>/`, `export/inference_smoke.json` |
| Completion inventory | `engineering_receipt.json`; verify files rather than inherited narrative fields |
| Frozen v3 | `v2_data/biel_full_local_20261013_r2/fit/full_model.pt`, SHA256 `fcb413cecbf4c929a00a567ba0d6865435e10dd2b36573109c631bdf4004c622` |
| Dataset/runtime | Resolve from verified bindings; retain native33/all64, row IDs, LV95 coordinates and capture identities |

Original split: 178,684 train / 41,421 validation / 55,321 sealed test. Original validation informed stopping; it is not independent confirmation. Internal folds drawn from foundation training were already seen by that foundation.

## Findings and interpretation

Saved production conditional image energy scores, lower better: detached 0.35050, joint 0.33953, no-language-distillation 0.34071, frozen-heads 0.34068; raw-teacher nearest captures 0.32862. Detached gain versus its unconditional predictor is 0.00569, block interval [-0.00201, 0.01301]. Joint variants have small positive gains over their own unconditional references but poor spread diagnostics. This establishes neither absent geographic structure nor independent geographic generalization.

Shared-code spread is approximately 0.140 / 0.029 / 0.028 / 0.468 in the same order. Diagnose centered structure, effective rank and decoded predictions before calling an entire representation or predictive law constant: learned decoders can amplify small differences. Detached visual/relational and local/part language point estimates improve over the control, but scene language cosine decreases from 0.93157 to 0.92451. Correct “every language readout improves” in current summaries without changing saved numerical evidence. No independent language-grounding result follows.

## Work package 1  Stable codes and geographic readouts

Build an identity-bound, resumable cache command for clean inference codes and necessary fixed measurement targets from the preserved detached and frozen-v3-control models. Record model/source hashes, row order, split/capture identities, precision, target definition, completed chunks and read ledger. Refuse forbidden rows, changed bindings and incomplete chunks. Write atomically. Estimate size and read cost before full materialization; do not duplicate the bundle or cache every native tensor. Fit statistics only on the designated training side.

Add centered covariance/effective-rank diagnostics, variation relative to a common offset, bounded pair distances, decoder sensitivity and content/arrangement retention. A larger scalar spread is not success. Do not replace native geometry with a reduced projection. Any compressed head target is diagnostic, with retained/omitted information reported and scores in the common fixed target space.

Implement standalone fitting on fixed codes: conditional, unconditional and single-component heads plus existing nearest-capture references. Each head needs independent validation stopping/best-state logic and exact recovery; three final refit epochs are not demonstrated convergence. Expose a small configurable set of mixture sizes, variance settings and spatial scales, keeping the incumbent. The coordinate basis is already multiscale. Supply the comparison driver without executing the sweep.

Keep raw-teacher and decoded-code nearest-capture scores distinct to expose decoder loss. Match weighting, target space and reference identities. Capture-balanced weighting does not imply equal-area coverage.

## Work package 2  Predictive law and calibration

Training currently evaluates an ambient Gaussian-mixture density at sphere-normalized codes. Inference samples the Gaussian mixture and projects samples to the sphere before decoding. The ambient likelihood is not the projected distribution's likelihood. Document the exact new law/objective and treat its role in miscalibration as a hypothesis.

Preferred first implementation: fit the actual projected/decoded predictive distribution against fixed teacher-derived targets using a proper distributional score, retaining the old likelihood as comparator. A support-correct directional likelihood is an alternative if tractable and independently verified. Freeze encoder/decoder in standalone head comparisons; avoid a large new density architecture without evidence.

Derive the score estimator, weighting and gradient path. Mixture weights, means and scales must receive intended gradients: naive categorical sampling may silently omit mixture-weight gradients. Check against an independent small analytic/enumerated reference, including one-component and equal-component cases. Preserve off-diagonal pair estimation, deterministic evaluation samples, Monte Carlo uncertainty and saved-prediction reproduction.

Use complete calibration rank distributions and supported strata, not rank-0 alone. Known-answer tests must include too-narrow, too-wide and shifted forecasts. Verify and correct the inherited rank-S prose: a high rank-S share is not automatically evidence of underdispersion. Distinguish code-space diagnostics from decoded-prediction calibration; preserve old numeric artifacts and document interpretation corrections.

## Work package 3  Guarded joint learning

Implement explicit protection of between-observation diversity alongside fixed-target visual/spatial retention. Variance/covariance regularization is a starting point, not proof of semantic structure. Use sufficiently supported capture-diverse statistics; batch 32 cannot establish full rank for 256 dimensions. Track effective rank, decoder dependence, rare configurations and retrieval. Do not pass by adding irrelevant noise or placing all content in a bypass.

Build one alternative to raw latent-density maximization: observed image/location alignment combined with existing visual/relational/language objectives and diversity/retention constraints, followed by a calibrated readout on fixed selected codes. Compare with the unchanged detached representation and the original joint objective plus regularization alone. This separates objective replacement from anti-collapse protection. Keep v3 frozen initially; this is a controlled repair, not an architecture sweep.

Specify pairing, alternative plausible locations, negatives and capture/provider controls before coding alignment. Exact image/camera-coordinate pairing is observed; nearby GPS does not establish visual correspondence. Several configurations can occur at one place and distant analogues must remain possible. Do not silently make all nearby views identical or every unpaired location a verified semantic negative. If an alignment formulation conflicts with distribution-valued geography, explain the exact conflict and implement a coherent minimal alternative with a known-answer test.

Make selection policy explicit and matched across controls. The old summed stopping objective includes geography even when its gradient is detached, so geography can still affect checkpoint selection. Select using separately reported comparable fixed-target outcomes and retention/calibration requirements. Record defaults and proposed ranges as engineering choices, not user-adopted scientific constants.

## Work package 4  Configuration and geographic validation

Retain current image/cell energy scores. Add a compact fixed-target panel of supported element co-occurrences, directed part relations and position-sensitive configuration measures. An image-mean descriptor alone cannot establish prediction of arrangement. Targets must be fixed independently of the candidate fit; preserve availability/masks and uncertainty. Do not invent named landscape types or linguistic relation targets.

Synthetic checks must distinguish: identical element marginals with changed arrangements; multiple configurations per location; distant analogues; sharp boundaries; different spatial correlation lengths; capture imbalance; and provider/camera confounding. Any added dependence-sensitive score must detect its intended change rather than reward smoothing. Bound pair computations; no population all-pairs matrix.

Support distinct readout-only, capture-held-out and contiguous-region protocols. Cached production-code holdouts are readout-only because those images influenced the production adapter. An unseen-adapter territory claim requires fitting that adapter outside the territory, while still disclosing foundation exposure. Statistics, caches, neighbor banks, selection and uncertainty must respect each protocol's training side. Keep the outer test sealed during engineering and selection.

## Language and inference continuity

Preserve measured DINO.txt access and truthful text/correspondence availability. No verified pairs means inherited alignment. Commons titles are not automatically visual descriptions. Implement audited hooks for verified image/region text and observed or independently annotated relational phrases; do not invent prompts or annotations to fill missing evidence.

Retain photo, in-footprint location and supported-text exports with exact identities, support and structured unavailability. Export and evaluation must implement the same predictive law. Full UI redesign is outside this handoff.

## Verification and deliverables

Use versioned configuration/output paths and source snapshots; never alter completed-run snapshots. Required checks:

- Forbidden-split and binding refusal, capture weighting, training-only statistics and reference-bank isolation.
- Synthetic geographic/configuration controls and diversity gradients without loss of retained detail.
- Predictive-law and gradient correctness, calibration direction, score reproduction and export parity.
- Exact interrupted/uninterrupted standalone-head and joint recovery, including partial validation batches and next epoch.
- One bounded real native33/all64 forward/backward, cache/reload, score and export chain with read IDs and zero outer-test reads. Use certification-sized cohorts, not substantive model selection.

Write `engineering_report.md` and `engineering_receipt.json` under the new root: work-package state (built / tested / not run), code/recipe/source hashes, tests/failures, measured runtime/RAM/GPU/I/O, cache-size projection, reproduction/resume commands, proposed development/production commands and remaining choices. Keep receipt prose current. Count model exports separately from smoke-test JSON; the prior “eight exports” included the smoke test, and the prior receipt retained pre-production narrative fields.

Update the Biel lane in CAMPAIGN_STATUS with actual state, preserving other lanes. Accepted measurements belong in RESULTS; unbuilt proposals remain in FUTURE_WORK. Return a concise completion message in this existing chat linking the report and stating whether the next comparison is ready. Engineering certification is not a geographic-field or human-concept validation.

## Method references

- [VICReg](https://arxiv.org/abs/2105.04906): explicit variance/covariance regularization, not Biel validation.
- [GeoCLIP](https://arxiv.org/abs/2309.16020): image/location alignment precedent, not local distributional-field validation.
- [Scheuerer and Hamill](https://repository.library.noaa.gov/view/noaa/22327/): dependence-sensitive scores alongside energy scores; verify applicability to the fixed targets.
