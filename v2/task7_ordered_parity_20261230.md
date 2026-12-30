# Task 7: retained national score reconstruction

30 December 2026. **Execution complete; equivalence failed on all three retained views.** This closes the selected engineering test. It does not complete a scientific experiment or admit national production.

The reconstructed scores cannot currently replace or be mixed interchangeably with the original saved scores. The original imagery, features, scores and both execution receipts are preserved. This mismatch neither validates nor invalidates analyses that directly used those saved scores.

## Comparison and result

The frozen runner consumed the retained FP32 aligned patch arrays for faces 1, 2 and 3 of Apple capture `10373530999037468135:2147486411`. It applied the canonical pooling, historical quantization, sparse dictionary, exterior mask, content/configuration solve and frozen projection. No image was decoded and no vision backbone was run. Face 0 has no retained bridge input and remains excluded.

Each view supplies 2,112 projected scores: **6,336 compared values**. The predeclared gate requires matching supported status and mask bits, finite scores, and maximum absolute error no greater than `1e-6 × max(1, reference maximum absolute score)` per view. The threshold is therefore 0.000001 for each of these views.

| Original face | Maximum absolute score error | Relative vector L2 difference | Exterior patch flags differing, out of 64 | Verdict |
|---|---:|---:|---:|---|
| 1 | 0.00451825 | 4.986% | 1 | Fail |
| 2 | 0.00346867 | 4.011% | 1 | Fail |
| 3 | 0.00368295 | 2.712% | 0 | Fail |

All three views remain supported and all scores are finite. None is bitwise equal. Relative L2 is a numerical discrepancy relative to the saved score-vector norm, not a landscape effect size or predictive error. The errors exceed the fixed threshold by approximately 3,469–4,518 times. No tolerance was relaxed.

## Startup correction and limits

The first attempt used the retained `attention_pass` runtime and failed on a transitive `pillow_heif` import before producing scores. The import was needed by an image-cropping module even though this route does not decode imagery. The startup preflight had not covered this import chain.

The coordinator explicitly allowed **one runtime correction**, a disclosed deviation from the roadmap's original one-attempt allowance. An import-only preflight passed in the repository-standard `baukultur_vpr` conda environment, then the unchanged runner completed there. No dependencies were installed and no scorer, fixture or tolerance changed. Both attempts remain recorded; there was no third attempt or diagnosis expansion.

The corrected runtime uses PyTorch `2.12.0.dev20260401+cu128`, NumPy `1.26.4`, pandas `3.0.1`, PyArrow `23.0.1` and pillow-heif `1.3.0`. It differs from the recorded `attention_pass` runtime. **That change could account for some or all of the discrepancies; its contribution has not been isolated.** The result is a failure in the runtime actually tested, not proof of failure in every runtime. Source hashes were unchanged. The existing full asset-hash receipt was reused with unchanged file-stat guards; large model assets were not independently rehashed again.

## Verification and measured costs

The coordinator's independent checker read the original saved reference rows and reproduced the comparison using scalar arithmetic. All four reference-array/support checks and 27 numerical/status checks passed. Output hashes also match the completion receipt. These checks confirm the reported failure; they do not independently regenerate the upstream scorer or certify image geometry.

Claude Fable reviewed the supplied outcome and disposition, with no tools or numerical replay. It agreed that substitution is not admitted. Its assertion that changing runtime could not create the failure was rejected in the [coordinator disposition](/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/task7_ordered_parity_20261230/fable_disposition_review/root_disposition.json). Runtime causation remains unresolved.

| Operation | Wall time | CPU time | Process peak RSS | Outcome |
|---|---:|---:|---:|---|
| Recorded-runtime attempt | 6.11 s | 2.38 s | 1.33 GiB | Import failure, no scores |
| Corrected-runtime attempt | 4.07 s | 3.76 s | 1.79 GiB | Comparison complete, parity failed |

Both commands went through the shared 40 GiB admission gate and the locked RTX 4090. Queue checks and lock-settling time are additional to the command times. Neither breached a resource bound. The corrected command's CUDA allocator peaked at **4.25 GiB allocated / 4.34 GiB reserved**; the two-second external monitor missed that brief peak. OS input-block accounting totals about **1.75 GB** across both attempts; it is not exact logical model-input accounting. The monitor counted 113,139 owned output/cache bytes at the corrected command's close. Later receipts are additional. The independent arithmetic check took 0.0042 s after imports; its reported process RSS was 1.67 GiB. Fable took 15.97 s and reported $0.2831 list-price usage, not a measured account-credit charge. Complete coordinator/model costs were not metered.

The [checkpoint](qualification_task7_ordered_parity_checkpoint_20261230.json) binds the comparison, runtime admissions, costs and reviews. [Raw comparison](/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/task7_ordered_parity_20261230/operation_runtime_correction/run/comparison.json) · [Independent output check](/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/task7_ordered_parity_20261230/independent_output_check.json).

## Consequence for the programme

This route has not qualified for score substitution, regeneration or national gap-filling. Before such use, a separately selected diagnosis would need to locate the discrepancy, followed by a fixed-criterion comparison. Three faces from one capture cannot establish national coverage, throughput, byte-identical reproduction or repeat-place reliability.

Task 8 remains the next numbered task: finish the graph consumer against its own saved measurements and original instrument. It does not require pretending Task 7 passed or repeating vision inference. It has not been dispatched. Task 7 is closed with a failed qualification; automation remains paused.
