# Task 7 repair: preserve decoded pixels and processing context

30 December 2026. **Repair complete at the revised contextual-fixture scope.** The repaired runner reproduces all three original national content/configuration score vectors when it preserves both the canonical decoded pixels and original four-view processing context. The final run passed, independently checked against the original saved rows. The old three-view teacher fixture remains a failed comparison.

## What was wrong

The earlier comparison verified identical JPEG files and consistency within the retained teacher archive. It did not establish that those files had been decoded into the same RGB pixels as the reference route. The project environment uses Pillow 11.1.0/JPEG 9.0; the teacher environment uses Pillow 12.3.0/libjpeg-turbo 3.1.4.1. Across the three views, 97,247–122,813 of 804,972 channel values differ, with maximum differences of 21–36 on the 0–255 scale. Each environment's `convert('RGB')` and direct RGB decoding agree internally. Identical file hashes were an insufficient input contract.

The controlled diagnostic uses the same original model source and bound weights. With the current project runtime held fixed, switching only the decoded pixel arrays produces score errors of 0.00349–0.00447 relative to the saved reference. This establishes a consequential decoder contribution. It does **not** explain the entire old teacher discrepancy: teacher-pixel features generated in the project runtime still differ from the retained teacher features. That residual runtime/extraction difference remains unlocalized.

There is also a smaller processing-context effect. The original route scored four views together. Canonical B4 and B1 vision patch tensors are bitwise equal in this diagnostic, but the subsequent numerical calculation changes slightly with batch size. Scoring only the three primary tensors leaves one face outside the unchanged tolerance (maximum error 2.73e-6); processing the original four together passes. This localizes that effect downstream of the vision tensors, without claiming a single kernel has been isolated.

## The corrected contract

The new fixture retains the original four-view batch through scoring and evaluates only the original primary faces **1, 2 and 3**. Face 0 supplies numerical batch context; it is not added to the evaluated population. This is an explicit change from the original three-input fixture, justified by reproducing the producer's actual processing conditions. It is not a retroactive pass for the failed fixture or evidence that arbitrary batches are interchangeable.

The image-free runner now requires a hash-bound reference-pixel receipt tied to the original score and crop receipts. It checks pixel identity before loading the aligned tensors or allocating a GPU, binds the producer's source/admission and completed operation, and verifies the retained tensor identities and four-view context. The canonical pixel receipt was reconstructed during this repair; it is **not** represented as an October producer record. Agreement with the saved scores supplies the retrospective reproduction evidence.

No original image, score, mask, dictionary, transformation or numerical tolerance was modified. The scoring bridge's mathematical implementation is unchanged. A regression test rejects matching JPEG hashes with different decoded-pixel hashes. The previous failed artifacts are preserved.

## Fixed comparison

The gate still requires finite FP32 scores, identical supported status and exterior-mask bits, and per-face maximum absolute error at most `1e-6 × max(1, maximum absolute reference score)`. It therefore remains 1e-6 for all three views, covering 6,336 values.

| Face | Old teacher fixture error | Canonical B4 diagnostic error | Final repaired-runner error | Fixed tolerance |
|---|---:|---:|---:|---:|
| 1 | 0.00451825 | 1.49e-8 | 1.49e-8 | 1e-6 |
| 2 | 0.00346867 | 4.47e-8 | 1.49e-8 | 1e-6 |
| 3 | 0.00368295 | 1.49e-8 | 2.98e-8 | 1e-6 |

The canonical B4 diagnostic has identical masks and sparse exterior evidence. Projected score vectors pass numerical tolerance but are not bitwise equal. The B3 failure and teacher-pixel arm remain in the diagnostic; neither is discarded.

## Execution and scope

Three startup attempts are retained: a pre-GPU decoded-pixel mismatch refusal, a missing text-tokenizer import, and a storage-guard stop when the model loader copied a local checkpoint into its private cache. The final diagnostic used isolated, existing text-only dependencies and links to the already bound authoritative weights. The single generated 1.213 GB duplicate was fully hash-verified against its retained original and retired; no unique measurement was removed. No remote model download occurred.

The successful diagnostic took 14.25 seconds of measured command wall time, 14.24 CPU seconds, 6.46 GiB process peak RSS and 7.88 GiB peak CUDA allocation. It retained about 44.25 MB of output/cache entries. Queue admission/settling time is additional. Input/cache limits were explicitly revised after the observed setup failures; these were not successful first-attempt execution. All attempts are bound in the [checkpoint](qualification_task7_repair_checkpoint_20261230.json).

The final repaired runner took **4.08 seconds** wall time, 3.78 CPU seconds, 1.79 GiB process peak RSS and 4.25 GiB CUDA allocated / 4.39 GiB reserved. It wrote 113,562 bytes including its small cache and command receipts. No vision tower was run in this final check. Across all five repair attempts, measured command wall time was **34.63 seconds** and CPU time **30.40 seconds**; the common gate adds 90 seconds of admission checks and 45 seconds of settling per launch. These totals exclude the decoder/source checks and coordinating-model time.

Six regression tests and the actual archive preflight passed. The coordinator's separate scalar comparison passed **29 checks**, including exact original reference rows, all three score tolerances/masks, exact sparse evidence, source/output hashes and rejection of the actual old teacher fixture before any torch import. It took 0.0069 seconds after imports.

Claude Fable independently replayed the saved diagnostic arrays with its own numerical code and accepted the revised contract with the limitations above. It did not review the final runner execution; that was checked separately by the coordinator. Fable's review took 124.29 seconds and reported $1.3412 list-price usage, not measured account-credit consumption. One disclosed review comparison incorrectly mixed native and projected quantities; the coordinator excludes it completely. Full coordinator/Sol costs were not metered.

[Final raw comparison](/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/task7_repair_20261230/corrected_parity/operation/run/comparison.json) · [Independent root check](/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/task7_repair_20261230/root_repaired_check.json) · [Claude review](/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/task7_repair_20261230/fable_review/review.md).

This repairs a bounded engineering prerequisite for using the frozen national representation in the five-family programme. It supplies no new scientific finding, national throughput forecast or byte-identical regeneration guarantee. General extraction/batch portability and nationwide coverage remain outside this three-view check. Task 8, the saved-measurement graph consumer, remains the next numbered task and has not been launched. Automation remains paused.
