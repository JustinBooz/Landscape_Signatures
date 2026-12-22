# Predictive landscape representation: engineering and independent review

User authorization, 25 October 2026: “Ok, can you hand this off to Claude for an engineering and review loop (Claude engineers and you review until the engineering reflects the design)?”

**Claude implements in the existing Biel Study session; Codex reviews and returns concrete corrections until the implementation reflects the revised design.** The controlling design is [Learning landscape signatures through prediction](predictive_landscape_representation_design_brief_20261025.md). Read its current revised version in full; it supersedes the version originally sent for conceptual review. This handoff specifies implementation and verification, not another conceptual review alone.

## Ownership, scope and completion

Repository: `/home/jubooz/landscape_signatures`. Claude session: `5822eb67-07bf-401f-a77e-540341b85fa4`, **Biel Study**. Engineering root: `v2_data/predictive_landscape_engineering_20261025/`. Codex owns `review_state.json` and `reviews/` there; Claude owns implementation, generation submissions and `handoff_ack.json` / `review_ready.json`. Preserve unrelated working-tree changes and all completed models/generations. Use the existing conda environment `baukultur_vpr`, not uv/venv.

Authorized: experiment specification, code, metadata/feature adapters, synthetic known-answer tests, bounded local reads of cached imagery/metadata/features, and small engineering forward/backward, recovery and export checks using existing qualified inputs. Such checks verify the implementation, not empirical model selection. Prefer CPU; any necessary accelerator check must use existing admission/card ownership controls and preserve the live inference services. Declare the bounded cohort and steps before a fit check.

Do not launch panorama downloads, new teacher extraction, substantive training/model-selection campaigns, paid compute, national processing or deployment. Build and test the commands and preflights needed for later execution. Keep the outer test sealed. Never restart older tasks merely because they remain in the session task list.

The old Apple-2021 generation is immutable. The proposed recapture dataset is separate and versioned; inspect later-year candidates already on disk without admitting them into old manifests. A passing code battery is not a qualified recapture dataset or permission to launch.

Completion means: required code and recipe exist; independent review findings affecting design fidelity are closed; necessary bounded checks reproduce against the submitted source/input identities; runnable commands and remaining data prerequisites are explicit. Report code certification and experiment readiness separately. Missing later-year features are not a reason to replace independent encounters with same-panorama prediction or to fabricate a successful real-data chain.

## Read and reuse

Read AGENTS.md, v2/README.md and the current DECISIONS/CAMPAIGN_STATUS/RESULTS entries. Then:

- The revised design brief above, especially sections 3–7.
- `v2_data/predictive_landscape_review_20261025/{audit_apple_repeat_candidates.py,apple_repeat_candidate_audit.json}` and their bound metadata inputs. These are candidate proximity counts, not qualified pairs.
- `graph_pipeline/attention_lane/biel_field/targets.py` for unit-cell and four-band measurements. Reuse the measurement operator, not its target-exterior-dependent query sampler.
- Existing Biel camera/view sidecars, `place_model/eval2/correspondence.py`, frozen teacher stores, and shared/campaign overlap inventory. Authenticate actual data contracts, original positions and feature identities; sampled Q64 is not an 8 × 8 grid.
- Existing certified resumable driver/locking patterns. Extend in a separate small module rather than rewriting a completed pipeline.

## Required engineering

**Independent-encounter manifest and adapter.** Preserve original panorama/capture IDs, dates and precision, provider/campaign information, setting groups, crop transforms, camera/FOV/pose provenance, qualification evidence, feature identities and original partition membership. Distinguish metadata candidates, photographically/geometrically qualified matches and feature-ready pairs. Unknown campaign identity remains unknown. Count independent settings/campaigns separately from crops and pairs. Existing qualified cross-capture examples may support a bounded adapter check; absence of qualified later Apple features must produce an exact missing-input manifest.

Support separate protocols for unseen captures of represented settings and settings excluded from fitting. Verify target withholding and leakage against actual records, including transitive duplicate/setting relationships. Do not move protected rows or let a target's sibling views/aggregates enter context. The sealed outer partition must not be loaded for this work.

**Compact model and finite recipe.** Shared context encoder → compact Z → query-conditioned aligned-feature predictor. All observational content passes through Z. No decoder skip path to full context tokens; no learned place/capture/campaign lookup IDs or implicit geographic shortcut. Queries use independently chosen positions and available camera information, not target content or target-derived support. Specify three latent budgets plus a generous reference, comparable decoder capacity/training effort and recorded parameter counts. The initial objective is fixed-feature prediction. Depth/graphs and distributional decoding remain optional extensions, not prerequisites.

**Executable comparisons.** Query/acquisition prior; pooled context; positioned context; non-learned copy/continuation with prior fallback; content/acquisition-matched wrong-place context; correct versus reassigned directions/positions. Match permitted query information across arms. Copy must not use target-derived alignment unavailable at inference. Build the optional small same-panorama diagnostic with adjacent/opposing and overlap-excluded reporting, but keep independent captures central. Pooled contextual features are not assumed devoid of implicit spatial information.

**Evaluation and selection.** Implement Euclidean error of the concatenated means of unit aligned features in the four image bands. This is a joint content/arrangement measurement. Also report pooled-content, centered-band and detailed feature errors, with explicit empty-band/missing-support behavior. Predict at a fixed target-independent query grid before applying scoring masks. Evaluation must consume saved model predictions/checkpoints, not substitute teacher statistics.

The finite recipe fixes its primary spatial-versus-pooled comparison, practical effect and content-retention tolerances, arrangement/setting dependence requirements and selection rule before fitting. Explain numeric choices as engineering defaults, never user-established scientific constants. No threshold chosen after observed outcomes. Aggregate uncertainty by setting and campaign without treating sibling crops/repeated combinations as independent samples; disclose sparse-group limits. Separate shared-visible from unobserved target content, provider/date/displacement/change strata and the two transfer protocols. Neither cross-year correspondence nor bidirectional training is labelled forecasting.

**Resumption and interface proof.** Bind code, recipe, feature generation, camera convention, dataset/split and target identities. Atomic checkpoints and stage completion must reject changed bindings and incomplete artifacts. Include export/reload parity and exact interrupted/uninterrupted recovery, including sampler/random state and a partial final batch. Deliver a dry-run/preflight path that reports readiness and missing inputs without training, extraction or downloads.

## Review evidence and acceptance checks

Provide meaningful known-answer tests covering:

1. Whole-target-capture isolation, forbidden partitions, same-panorama versus independent capture identities and duplicate/setting groups.
2. Predictions unchanged when target features, scoring masks or target sibling records are altered while allowed context/query remain fixed.
3. Actual compact bottleneck and no learned ID/bypass route; all prescribed budgets instantiate and train under the finite recipe.
4. Baselines/interventions run on the same permitted inputs; copying unavailable geometry fails explicitly, and wrong-place donors respect groups and acquisition/content matching.
5. Independent arithmetic for band/centered/content metrics, swaps with identical pooled content, smoothing, missing/empty bands and irregular token positions.
6. Actual prediction/evaluator/export chain, fit-only statistics and controls, grouped uncertainty and decision-rule behavior on known pass/fail cases.
7. Changed-input/checkpoint refusal, exact resume and interruption-safe outputs; preflight never silently launches heavy work.
8. A bounded real-data contract check with exact read IDs, feature/type/shape joins and exclusion reasons. If a real independent-capture forward chain is unavailable, state precisely why and test adapter behavior on authenticated existing features without calling that empirical readiness.

## Submission and repair loop

First write `handoff_ack.json` with this session ID, the design/handoff hashes, intended paths and scope. Implement an explicit experiment recipe/spec and source. Write `generations/r1/engineering_report.md`, `engineering_receipt.json` and a manifest of submitted code/config/input identities; preserve immutable submitted source snapshots or exact equivalent versioned evidence. Include tests, commands, measured resources, feature/data readiness and an executable acquisition/extraction plan for missing inputs (unlaunched).

Atomically publish root `review_ready.json` only when the revision is ready for independent review, with revision ID, source-manifest identity, report/receipt paths and separate code/data readiness fields. Return a concise message in this same Claude chat. Do not self-declare independent acceptance or change a submitted generation while Codex is reviewing it.

Codex will inspect code and rerun necessary checks independently, write `reviews/rN/{review.md,review.json}` with material findings and reproduction commands, and send the fixes to this session. Address all findings, explain any evidence-based disagreement, and submit a new immutable generation with a closure mapping. Routine implementation choices do not need Justin's approval. Escalate only a genuine design conflict or unavailable external prerequisite, with a concrete proposal.

Codex accepts only when the required implementation matches the design and evidence; this does not certify landscape meaning or authorize the experiment. Keep CAMPAIGN_STATUS factual, RESULTS limited to accepted evidence and FUTURE_WORK for remaining unbuilt ideas. Avoid duplicate state summaries. A completed loop ends with a concise readiness report and the exact remaining acquisition/extraction/training steps, if any.
