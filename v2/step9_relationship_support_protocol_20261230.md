# Step 9: finite relationship-support assessment

Frozen before new relationship effects, 30 December 2026. This finishes the selected support subtask using the existing 414-panorama repeat experiment. It does not reopen October's established configuration contribution to scene reconstruction.

## Question and inputs

Which existing panorama comparisons have complete measured within-face relationship support, and what descriptive repeat contrasts can that support sustain? Reuse the fixed eligibility manifest, measurement receipts, public layer-12 graphs and geographic/date-pair quartet plan under `step9_repeat_validation_20261230`. Photographic acceptance and teacher measurement support are separate. No imagery, inference, training or collection is added; masks, populations and greedy pair selection remain unchanged.

The support census reads all 828 unit receipts and ring summaries, 3,312 teacher metadata files and only the E/U members of the teacher arrays. Graphs are initially stat-only. The producer requires at least eight E cells and no more than eight U cells, per `scripts/cloud/biel/teacher_core.py` and `teacher_engine.py`. Count each failure reason, partial support, complete rings/captures and eligible original quartets by area/date/arm. Check correspondence against saved statuses. Preserve all exclusions and missing values explicitly.

## Fixed descriptive readout

After support is frozen, read only graphs from captures with both four-view rings complete. Reuse the 15 scalar columns of `step9_crop_phase_relations.py` and the equal-eight-face operator of `step9_augmentation_relations.py`: geometric separation/elevation, relative azimuth, attention-weighted geometry, touch, relative depth and occlusion. Each column needs an observed mean in every face. Unknown is not zero; neutral observed depth/occlusion categories retain their original definitions. Save directed denominators and categories.

Unweighted bidirectional sine is algebraically zero, and target elevation duplicates source elevation. Keep these raw columns for auditing; suppress interpretation and ratios for those two. Report all other columns individually, with no selection of favorable outcomes or cross-column score.

No same-index face matching across visits, compass-heading dependence, cross-face edge imputation or partial-ring panorama averages are permitted. Relative angular coordinates remove a common coordinate rotation from the within-face readout. They do **not** establish invariance to physical changes of the crop grid.

For each original all-quartet and greedy-quartet selection, admit a quartet for a column only when all four captures have complete eight-face column support. With scalar values `iA, iB, jA, jB`, calculate:

- Repeat contrast: `(iA-jA)*(iB-jB)`.
- Same-place distance: `((iA-iB)^2+(jA-jB)^2)/2`.
- Within-visit between-place distance: `((iA-jA)^2+(iB-jB)^2)/2`.
- Cross-visit between-place distance: `((iA-jB)^2+(jA-iB)^2)/2`.
- Verify contrast equals cross-visit between-place minus same-place distance.

Report means within each original area/date/arm stratum and selection, with actual distinct captures, repeat pairs and overlapping quartet counts. No pooled national estimate, p-values, confidence intervals or independent sample-size interpretation. Strata without eligible comparisons remain unrun. Do not rematch after support filtering. No new wrong-place reference is run.

For every complete capture, also report squared displacement between its phase-0 and phase-45 four-view means. Show the equal-unique-capture mean on each admitted stratum's exact captures beside its repeat distances. This is a **four-view phase sensitivity diagnostic**, not qualification of the balanced eight-view instrument: that requires shifted eight-view ensembles unavailable here. Do not turn its ratio to a repeat distance into a qualification threshold. No single-ring repeat sensitivity is added.

Describe whether complete-face counts themselves persist across visits using the same pre-existing quartets and the same scalar distance/contrast equations, with counts as the variable. This is a selection diagnostic in count-squared units, not a landscape relationship effect.

## Review, resources and stop

Claude Fable's prompt-only opinion is saved under `step9_relationship_support_20261230/fable/`; the disposition qualifies its suggestion of self-qualification and its heading-invariance wording. An independent implementation checks the changed support joins and comparison arithmetic, and a deterministic selection of graph-level scalar calculations without importing producer arithmetic. Evidence extraction alone does not establish scientific validity.

Operational forecasts, not user monetary limits: census metadata about 100 MB cumulatively including diagnosed failed attempts; selected graph reads below 527.1 MB (the entire graph population's stat size), CPU minutes, working RAM below 2 GiB and outputs below 30 MB. Stat the actual selected inputs before reading. Preserve source bindings, actual bytes, elapsed time, peak memory where measured and retry history. Use the existing conda environment and local CPU only. Exceeding a forecast must be disclosed and assessed against real resources, not disguised as a user budget breach.

Stop after one supported descriptive calculation and independent check, or an exact no-support result, then issue the five-family handoff. October configuration reconstruction, panorama own recurrence, unresolved incremental configuration information and restricted relationship support remain separate findings. Do not start a successor, national extraction or heartbeat.
