# Local control execution repair, 2026-10-07

User authorization: “Fix it! Finish them!” Controls α=.25, .5 and 1, β=0.

## Finalization

The .5 and 1 controls have converged trackers but fail the final W orthogonality
check. The earlier repair reset convergence, so another polar update reproduced
the same roundoff error. The new isolated finalizer preserves the original failed
checkpoint, trace, configuration and result with full SHA256 identities. It only
admits a converged visual control with no recorded objective rises and a sole
orthogonality failure; centering, whitening and finiteness must already pass.

For 1e-12 < max|WᵀW-I| ≤ 1e-10, apply W' = W + W(I-WᵀW)/2. Require the original
1e-12 orthogonality tolerance and relative Frobenius change ≤ 1e-10. All other
state arrays and the converged tracker remain unchanged. The original fitter
then performs its original final checks without another training pass and runs
selection evaluation on the corrected state. Previous training objectives remain
labelled as pre-correction; the correction has its own receipt. No acceptance
tolerance, model, objective, population, input generation or model module changes.
This is a bounded final-state numerical correction, not new scientific evidence
for the interpretation of a control. Failure of any guard remains a failure.

CPU fixtures verify correction/refusal behavior and original-fitter integration
with a forbidden training source, unchanged convergence history and zero extra
passes. Production results and their verification receipts are recorded in RESULTS; live execution is recorded in CAMPAIGN_STATUS.

## Pass memory

The original run_passes retains the previous `stats` object while evaluating the
next pass_stats call. These large consumed arrays and W-dependent caches need
not survive the callback. A source-checked execution adapter deletes this local
reference after the callback, without changing arithmetic or operation order.
Three-pass CPU results (W, B, tracker and logs) match exactly; a weak-reference
test asserts prior statistics are gone before the next pass. A GPU fixture uses
the established 1e-6 sparse-atomic comparison tolerance. The existing temporary
subtraction adapter is retained. No scientific module is edited.

The α=.25 run at batch8 was stopped with four completed passes preserved. Its
unsaved partial pass must be replayed. The initial restart used batch128. The current runner uses batch1024 with the
tested memory adapters and fixed-operator host placement described below,
retaining the existing OOM backoff, original model and full stream.
On an orthogonality-only final failure, invoke the same bounded finalizer.

## Ownership and evidence

This thread owns local controls; Axis Structure owns cloud geography. The main
scheduler is paused during local recovery to prevent duplicate dispatch; the
recovery units explicitly select physical GPUs via CUDA_DEVICE_ORDER=PCI_BUS_ID.
After the two finalizations finish, a supervisor moves the remaining control to
the freed 5090 only immediately after a saved checkpoint.
The initial finalizer launch omitted that ordering and failed loading a state on
the occupied GPU before any mutation. The corrected launch uses explicit ordering.

Scripts: `scripts/one_off/mlaxes_{finalize_controls,resume_control,release_pass_memory}_20261007.py`.
Fixtures/logs: `v2_data/local_control_repair_20261007/`. Failed-state archives and
correction/result receipts reside in each original trial directory. Operational
progress belongs in CAMPAIGN_STATUS; accepted measurements belong in RESULTS.

### Fixed-operator host placement

The batch128 production restart accumulated175,047 views in61.6s, with21.66GB GPU allocations. To release16GiB of persistent GPU storage, the fixed S and S_b dense operands are now kept in host RAM; S_tot and context S_b aliases move together. Their products with CUDA W stream1,024 complete rows at a time in unchanged float64, retaining every column and the original low-rank centering correction. No operator is approximated. A CUDA fixture verifies dense/blocked products (including low-rank corrections) at1e-12 and three-pass W/B/tracker agreement at the existing sparse-atomic tolerance. This allows a batch1024 attempt with original OOM backoff. Original model modules remain unchanged. `mlaxes_host_grams_20261007.py`; evidence `host_grams_gpu_tests.log`. Production pass timings and survival checks are recorded in CAMPAIGN_STATUS.

### Evaluation table reuse

The frozen-state evaluation repeatedly reconstructs `_tables(W,B,mu_c,dtype)`, including the large W×B product, within and across batches. A one-entry execution cache binds all three tensor objects by weak reference and mutation version plus dtype; any different object/version invalidates it. No query/input-dependent result is cached by this adapter. CPU inference matches; CUDA cached/uncached inference differs by1.35e-8, exactly the independent uncached repeat difference from sparse atomics in the fixture. Direct table mutation-invalidation checks pass. The original per-batch evaluation memo remains keyed by full state and batch fingerprints. This adapter is evaluation-only in the finalizer and in the resumed runner; the latter installs it only when the original fitter enters evaluation. Sources/proofs: mlaxes_eval_tables_20261007.py and eval_tables_{cpu,gpu}_tests.log.

### Evaluation scratch lifecycle

Per-batch evaluation memos are recomputable scratch, distinct from authoritative
selection loss files and fit checkpoints. Completed memo parts may be removed
after convergence, saved selection outputs and their hashes are verified. The
resumed runner places new scratch on Data_1; finalizers reuse existing legacy
memos when available. Checkpoints, original failed-state archives and accepted
loss files are retained.
