# Multilevel axes: launch review, 2026-10-02 17:36

Review of Claude's implementation and the live `mlaxes_20261002` queue. The normative scientific design remains [the amendment](multilevel_axis_amendment_20261002.md); this review does not introduce a different model. **Preparation is usable and the visual fitting path is built. The queued adaptive search is not yet cleared as an implementation of the complete registered selection procedure.**

## Verified state

- Inventory, capture partitions, subset archives and accumulated moments have completed. The failed moments job recovered; do not restart these products.
- CPU eigendecompositions are running. The full-fit cell-centred decomposition finished at 17:16:39 (1,414 seconds); global and development bases and the selection ladders still precede the training drivers' receipt gate.
- The amended known-answer checks passed on both cards: the RTX 5090 log records 23/23 invariants at 17:18:02; the RTX 4090 checks and benchmark completed. The production benchmark receipt verified at 17:30:33.
- The benchmark **did not pass every capacity**: both H=2,048 configurations exhausted RTX 4090 memory during S evaluation. H up to 1,024 completed in this benchmark. Receipt validity means the measurements were saved correctly, not that all scheduled configurations fit in memory.
- Two development workers are armed and waiting for verified spectra and benchmark receipts. No development model had started at this review snapshot.
- This review independently ran `test_fit.py`, `test_evaluate.py`, `test_search.py`, and `test_fidelity.py`: **45 passed in 22.88 seconds**, CPU, two-core affinity. These are implementation checks, not scientific validation of fitted results.

## Changes needed for a reliable automatic search

### 1. Freeze dependence metadata before adaptive choices

`search.PathRule` currently falls back to positive point-estimate gain when the amended block design is unavailable. `content_cell`, penalty search and `_winner` also make adaptive choices. `_upstream` requires only spectra and benchmark; no dependence pilot is queued by the development driver. A final `select` pass cannot undo earlier pruning of unvisited alternatives.

Implement amendment §4.2's order: compute and freeze the training-only dependence receipt before architecture/ridge/head selection. **Predetermined baseline fits and their saved losses may proceed while that calculation runs.** Until the receipt is available, do not prune capacity paths, select a ridge, or declare a path winner. Distinguish waiting for that receipt from successful search completion and release GPU ownership if no independent fit remains. Re-read verified readiness at a safe decision boundary; `PathRule` is currently instantiated only once per worker.

After the pilot, a frozen descriptive fallback is permitted when dependence is unresolved. Its descriptive comparisons cannot produce an independence-based pass: `PathRule.compare` currently accepts a positive bootstrap lower bound without checking `inference_status`. Carry the unresolved status through selection and reporting.

Also review `dependence.freeze`: it can declare a diagnostic resolved if one curve closes while another remains open, even recording above-threshold correlations beyond the adopted range. Such contrary evidence must not certify independence. Preserve those curves and an unresolved conclusion where the required range cannot be bounded; do not tune the block size to rescue a candidate.

### 2. Remove the superseded fidelity fallback

`search.ceiling_of` falls back to the old R12 denominator in `moments.spectra` when the new `fidelity` receipt is absent. This can choose a different capacity from amendment §3.

Use the amended `fidelity.build` calculation and a verified/certified fidelity receipt for capacity decisions. It is algebra on existing spectra and moments, not another corpus pass. Do not substitute the old crossing, and do not treat an uncomputed crossing as measured evidence for rank 32,768. Preserve explicit partial coverage and the largest computed rank when .95 is not reached. Certify the implemented path with the existing targeted algebra checks and provenance; do not clear all four amendment gates together.

### 3. Recover memory failures without changing the model

The existing outer driver retries a failed process, but this does not reduce the tensor allocation that failed. Before H=2,048 or larger evaluation runs, bound evaluation batches and temporary allocations using the card's measured headroom. On CUDA OOM, reduce the engineering batch/chunk size and resume the same trial with unchanged captures, tokens, weighting, H and Q. Record the retry and chunk size. Do not impose a scientific rank cap because the benchmark batch did not fit. Check one formerly failing case at the smaller batch; an entire new benchmark campaign is unnecessary.

### 4. Spend the first search budget on the first useful configuration fits

`Planner._b1` inserts all H control grids before `_b2` entries, and `runnable()` preserves that order. The workers can therefore spend much of the finite development budget on high-rank content controls before fitting any Q>0 configuration model.

Prioritize the starting-H controls and then its configuration path, while preserving the registered comparisons and budget accounting. Fit higher-H controls as their comparisons become needed. Cache exact reusable T quantities when W, means, population and weighting are identical across ridge trials. This is a scheduling/computation improvement, not permission to shorten the data or change the objective.

### 5. Separate completed trials, selection eligibility and model completeness

`Planner.valid` admits `unconverged` trials. Keep their outputs and costs, but do not silently certify a winner or prune alternatives using an unconverged fit. Record any exploratory ranking separately and apply the registered convergence requirement to promotion.

The runnable search currently uses alpha=0, beta=0: W remains the PCA basis while configuration B can be learned. Alpha>0, beta=0 visual joint controls are placed inside blocked B4 alongside the unfinished geographic engine. Initial fixed-basis fits are useful, but they do not complete the requested joint model. Schedule the already implemented visual joint controls after their required visual comparisons; unfinished geographic heads need not prevent that path.

`cli select` points to `search.run_select`, which does not yet exist. Implement it against saved losses and verified fidelity/dependence metadata while initial fitting proceeds. Without it the queue ends at trial generation, not a selected production instrument.

## Execution order for Claude

1. Preserve the running moments process and valid preparation. Make changes only outside its bound modules until the segment completes; do not invalidate its receipts through a concurrent core edit.
2. Correct the search readiness/fidelity handling and memory retry before affected decisions/trials. Start predetermined visual baselines as soon as their verified inputs are ready. Run and freeze the dependence pilot in parallel with independent baseline work within the existing hardware/memory gates.
3. Run the adaptive visual search once its metadata is frozen, prioritizing the first configuration fits. Report actual first-trial start and completion, not merely a waiting systemd unit. Check only the changed paths, including one production-sized formerly failing allocation.
4. Complete `select` and visual joint controls while fits run. Retain uncertainty, partial fidelity and incomplete search status explicitly.
5. Then finish geographic heads/joint fitting, production refits and the frozen-visual comparator. Calibration, final tests, corpus scoring, axis naming, place estimates and the 18-location study shortlist follow the frozen instrument. They are not blockers for the first visual fit and are not already delivered by it.

The existing scientific design is sufficient to execute this sequence. No new atom or mask campaign, hard spatial bins, artificial axis count, or new user design decision is required. This review changes documentation only; it does not stop the live jobs or silently replace Claude's frozen search code.

## Evidence

- Code: `graph_pipeline/explanatory_axes/multilevel/{search,fit,evaluate,fidelity,dependence,config,store,cli}.py`.
- Launch: `scripts/one_off/_run_mlaxes_20261002_devfit.sh`.
- Logs: `v2_data/logs/mlaxes_20261002_{moments,bench,check_c0,devfit_c0,devfit_c1}.log`.
- Outputs: `graph_pipeline/outputs_v2_vitl_multilevel_axes_20261002/`.

Timings are a snapshot. The first eigendecomposition took approximately 24 minutes; two further decompositions plus ladder construction and queue admission still remained. This supports an order-of-an-hour estimate for the input gate at 17:36, not a promised start time or a model-completion ETA.
