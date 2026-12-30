# Step 9: configuration contribution and predictor adequacy

30 December 2026. The user selected this bounded subtask after correcting the separation between this panorama-analysis chat and the spatial-mapping chat. **No mapping comparison is part of this experiment.**

The question is whether the earlier conditional predictor was limited by its 24 reference configurations, its input approximation, or its fit. It is not a new test of raw panorama repeatability. The completed extraction and 414-panorama repeat comparison are preserved.

## Fixed population and comparison

Use only the 48 already exposed development panoramas, their saved balanced eight-view dense moments at the 1024 tier, and the existing ten metadata-defined dependency folds. Controls contain all 3,072 non-azimuthal content and vertical coefficients. Provider and resolution are constant; camera hardware, leveling and verified campaigns are unavailable. No new imagery, GPU inference, protected test or 414-panel evaluation is included.

Two targets are compared separately: observed dense K2 configuration and a synthetic quadratic target computed entirely from the content/vertical controls. The latter is a diagnostic, not another landscape measurement. Its error can remain positive simply because finitely many training target vectors do not span a new target.

Keep the existing three ridge penalties, seed and kernel scaling. Reuse the old predictor's saved errors. Add three fixed comparisons: the same 24-input-landmark predictor with all training outputs; that predictor with a free mean/intercept; and the exact input-kernel version with all training outputs and a free mean. Report every setting, without an extended search or selecting a purported confirmation result.

For each target and fold, measure the best possible projection into the old 24-target span and the full training-target span. These target-aware oracle errors are diagnostic lower bounds, not attainable predictions. Full training matrices are applied in row blocks through matrix-free solvers; no dense observation-by-observation matrix is stored. Solver tolerances, rank decisions and failure behavior are frozen in the machine-readable protocol.

## Deliverable and interpretation

Return a single table of baseline error, both oracle floors, fitted errors, excess above the relevant floor, and within-target error/headroom ratios, with all fold values available. Verify the changed algebra on a small explicit feature fixture and independently replay the new empirical calculations. No repeated check of unchanged extraction is needed.

A prediction-error ratio is not a bound on content contamination of a repeat contrast. Low error does not itself establish landscape meaning; high error does not establish information independent of content. If the diagnostic leaves that distinction unresolved, report the measured reason and stop this subtask. Do not tune on the 414 already inspected captures or relabel them as untouched confirmation.

The finite stopping point is the checked adequacy/contribution-disposition table. It starts no national run, collection extension, Step 10 or heartbeat. The scientific claim remains conditional on actual results, rather than an invented pass threshold.

## Review and reproducibility

Sol Medium and actual Claude Fable supplied pre-run method opinions. Both recommended distinguishing the reference-span floor from fitting error. The coordinator rejected interpreting a synthetic prediction-error ratio as a contamination bound or a failed empirical planted generalization as automatically a code defect. A small algebraically reconstructible fixture serves the implementation check instead.

Evidence root: `/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/step9_contribution_20261230/`. The frozen `protocol.json` SHA-256 is `d5c639da121690282ab42de52b3fb6007c9284fdbb20ade15e2006bef81f68dd`. It defines inputs, models, tolerances, resources and stopping rules before the new numerical run. CPU, memory and read-volume forecasts are coordinator estimates, not user monetary limits; no paid compute is used.
