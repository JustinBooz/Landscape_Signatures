# Step 10: complete extraction/storage pilot

31 December 2026. **Complete at the registered engineering scope.** The workstation processed all **48 retained Google panoramas / 384 views** through the five-family teacher and a separate native DINOv3-7B arrangement route. Exact write/readback passed. The independent fixed two-capture check matched the saved Step 9 pixels, visual fields, moments, native patch bits and regional fields exactly. No scientific effect experiment was repeated.

**The decision-relevant result is storage.** The complete measured workflow produced **4.064 GB**, or **84.66 MB per panorama**. Native-array lossless compression saved **18.2%**. Existing national measurements therefore remain central: this pilot supports targeted missing extraction, not wholesale replacement. A much smaller subset of the produced files can preserve the current summaries, but omitting intermediate fields limits later reprocessing and needs a separate [retention decision](FUTURE_WORK.md#step-11-retention-and-production-scope-decision-31-december-2026).

[Registered protocol](step10_pilot_protocol_20261231.md) · [checkpoint](qualification_step10_pilot_checkpoint_20261231.json) · [five-family reuse inventory](/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/step10_pilot_20261231/reuse_inventory.md)

## What actually ran

The outcome-blind sample contains 24 panoramas at each stored source size, 1024×512 and 1664×832, balanced over source-file-size quartiles. All 48 already passed Step 9 photographic screening. The run read their original retained PNGs, matched angular sampling at 1024×512, rendered eight 518-pixel 90° views in two four-view contexts, and used the frozen producers and qualified middle-elevation band. This does not authorize lowering national image resolution or requalify arbitrary headings, poles, other providers or source containers.

The ViT-L/DINO.txt-head route produced dense regional content, national sparse codes, positioned moments, layer-12/18 class-token-to-patch attention and the completed exterior-supported within-face relationships. All **384 faces were measured** under that relationship policy; individual depth/occlusion relations can still be unavailable. Masks, provenance and unknowns remain explicit. The native-7B route separately retained its original bf16 patch bits, float32 regional pooling and float64/complex128 sector packets. These producers are not interchangeable, and the three national dense backbones are not the five representation families.

## Measured costs

The GPU stages ran sequentially. GB/MB below are decimal; memory is GiB.

| Measurement | Five-family teacher, RTX 4090 | Native DINOv3-7B, RTX 5090 |
|---|---:|---:|
| Captures / views | 48 / 384 | Same 48 / 384 |
| Qualified forward context | Four views | One view |
| Process-stage elapsed, including setup and readback | 229.89 s | 277.64 s |
| Model loading | 11.05 s | 4.36 s |
| Source verification, decode, rendering and prepared-image readback | 32.13 s | Reused those exact prepared views |
| Main measurement/consumer/storage loop | 180.22 s | Included in elapsed above |
| Final teacher bound readback | 5.54 s | Exact readback within each write |
| Peak process RAM | 6.07 | 25.91 |
| Peak allocated VRAM | 3.83 | 12.72 |
| Retained files, including views/metadata in their owning stage | 0.807 GB | 3.257 GB |

Together the process-stage timers total **8.46 minutes**. Outer observation totals approximately **11.53 minutes**, including the existing approximately 90-second admission wait per GPU stage, process startup and up to five seconds of observer sampling delay. The separate independent check used 3.23 CPU seconds, approximately 0.67 GiB RAM and 95.29 seconds of outer gated time. No inference retry occurred.

Native inference/pooling/transfer took **36.25 seconds**; ZIP/deflate compression took **180.58 seconds**, about **65.0%** of that process-stage elapsed. Readback took 41.68 seconds. This implementation spends substantially more time compressing than running the native GPU forward. The native consumer timer includes its moment serialization/readback and a small sync overlap; do not add every diagnostic sub-timer to obtain total elapsed.

The first teacher four-view unit took 3.231 seconds, versus a 1.839-second median for later units. Native first-face inference took 0.361 seconds, versus 0.094 seconds for the later-face median. Teacher four-view times by original source width were 1.429/1.901/2.417 seconds (minimum/median/maximum, 1024) and 1.481/1.793/3.231 seconds (1664). Mean preparation was 0.662 and 0.671 seconds per panorama respectively. This small, three-area, already eligible population does not establish national cost quantiles or national relationship eligibility.

Process syscall counters recorded teacher/native reads of **10.694/13.214 GB** and writes of **0.808/3.257 GB**. Storage-attributed `read_bytes` were **6.034/1.698 GB**, and `write_bytes` were **0.810/3.258 GB**. These are different quantities: page-cache hits, memory-mapped reads and helper processes limit interpretation. Whole-device counters are contextual and can include unrelated work. No cache was dropped; fsync plus exact compressed-array decoding is not a cold-device read benchmark. Outer GNU-time receipts also account for the launched command and its children. Observed peak pilot-directory allocation was **4.069 GB**; five-second sampling can miss transient peaks.

## Storage tiers: measured bytes and explicit capabilities

| Retained material | Measured total | Per panorama | What it preserves |
|---|---:|---:|---|
| Native patch bits plus regional fields | 3,110.01 MB | 64.79 MB | Full native fields and exact pooling outputs for further local analyses |
| Native sector packets | 146.38 MB | 3.05 MB | The frozen content/arrangement consumer; not a replacement for within-view fields |
| ViT-L visual arrays | 57.89 MB | 1.21 MB | Saved regional content, sparse codes, masks and specified patch-attention readouts |
| ViT-L positioned moments | 38.74 MB | 0.81 MB | The saved positioned readouts |
| Within-face graph JSON | 97.86 MB | 2.04 MB | Existing parts/edges, supported relations and explicit unknowns |
| Additional teacher arrays | 502.90 MB | 10.48 MB | Intermediate teacher measurements, including aligned patch and part/atom fields |
| Prepared view PNGs | 107.87 MB | 2.25 MB | Exact model inputs generated from retained original panoramas |

The native patch member compressed from about 3.426 GB to 2.736 GB; regional float32 members compressed from 402.70 MB to 373.74 MB. Dense floating-point fields compress modestly. Sparse-moment members compressed from 453.00 MB to 26.81 MB. These member counts include NPY headers before compression and exclude ZIP container overhead after compression; the total file table includes container overhead. The [per-field accounting](/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/step10_pilot_20261231/cost_summary.json) retains all fields.

A **candidate summary bundle** consisting of both sets of moments, ViT-L visual arrays, graph JSON and all current metadata totals **342.88 MB / 7.14 MB per panorama**. This is arithmetic over existing files, **not a built or validated production layout**. It preserves the precision of the retained values, but cannot support every later re-pooling, alternative part grouping or raw-field audit. Missing fields would require inference from preserved images and a pinned producer. The 16-view parity check is evidence of compatibility here, not a blanket guarantee of byte-identical future inference or original-container reconstruction. No files were retired and no precision was reduced.

## Conditional scale and schedule

The measured marginal full-workflow rate, excluding one-time native startup/loading and teacher loading, is **10.21 seconds per panorama**. Preparation, full retained outputs, consumers and readback remain included. The following are straight-line scenarios at the qualified four-view/one-view contexts and this source/support regime, not national forecasts. They exclude collection, an unknown national source mix, future scientific fits, independent production validation and downtime. Fixed model/admission costs recur per launched session.

| Hypothetical eligible panoramas | Measured-workflow marginal time | All pilot outputs | Candidate summary subset, compatibility untested |
|---|---:|---:|---:|
| 1,000 | 2.84 h | 84.66 GB | 7.14 GB |
| 10,000 | 28.36 h | 846.60 GB | 71.43 GB |
| 100,000 | 283.60 h | 8465.95 GB | 714.32 GB |

At 100,000 panoramas, the measured workflow would occupy about **11.8 continuous machine-days and 8.47 TB**. That storage requirement cannot be met by treating compression as the solution. The candidate subset would occupy about 714 GB, with the capability limits above; its production runtime and isolated consumer compatibility have not been measured. The pilot does not establish how many national captures have preserved complete panoramas. Existing counts of frames, captures and supported/scored views are not substitutes for that denominator.

The immediate sequence is therefore finite: **Step 10 is finished; Step 11 chooses the source population, compatible reuse and retention contract; Step 12 runs one approved batch; Step 13 conducts the selected national family/scale analysis.** A four-week national completion promise would be premature until that scope choice is made. It does not require restarting Step 9 or retraining a backbone/dictionary.

## Reuse and drive placement

The existing national dense/sparse products and October configuration/model remain reusable within their original contracts. Existing metadata already supplies frame/capture/support joins; no new indexing architecture is required. The [inventory supplement](/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/step10_pilot_20261231/national_inventory_supplement.json) is recorded as `national_inventory_supplement.json` in the evidence directory: its 16,576,564 frame rows and 9,945,391 metadata capture rows do not certify stored original panoramas or all-family common support. Missing offset views, local fields, true-layer attention and relationships must be counted for the chosen production population. They were not silently inferred from the 48-image batch.

The actual pilot used EXTERNAL_2 and left more than 575 GiB free. At admission it held about 580 GiB free; mounted NVMe DISK_1/DISK_2/DISK_4 had about 165/29/50 GiB free, respectively. Other mounted data volumes also have free space, recorded in `resources_before.json`; these are not reservations and filesystem/source obligations still apply. Placement in Step 11 can separate a finite active batch on a suitable SSD from sequential retained archives on existing slower drives. This pilot did not benchmark another drive, move originals or certify that every `lsblk` rotational flag reflects the physical medium behind a USB bridge. Root space was not used as bulk capacity.

## Verification and limits

All new arrays passed exact shape/dtype/byte readback after lossless write. An independently authored checker imported no producer numerical functions: all-48 receipt coverage and native byte totals passed; the two fixed source-resolution captures (16 views) exactly matched saved Step 9 pixels, visual fields, moments, native patch bits and regional float32 arrays. It charged 441,501,865 conservative read bytes under the 2 GiB allowance. This is adapter parity, not new scientific validation or an all-384 cross-run comparison. Relationship completion is the frozen existing policy; individual relationship correctness was not independently remeasured in this pilot.

Actual Claude Fable reviewed the design/resource interpretation in the existing saved session. Its corrections and coordinator disposition are retained. The call reported a **USD 9.6905 list-price estimate**; actual account charges and Codex credits are unknown. Sol Medium workers built the two adapters and the independent checker; Luna High extracted reuse evidence. Luna exceeded its six-reference limit by reading eight linked reports/checkpoints, while remaining below its byte allowance (189,259/500,000 bytes); that procedural overrun remains recorded separately from correctness. Coordinator cumulative metadata/source reads were not instrumented. Full data/model execution costs have the receipts described above.

**Established:** this exact source-to-descriptor workflow runs, preserves producer precision and has measured compute/storage costs. **Unresolved:** the national original-panorama denominator, national source/support mix and the candidate reduced-retention layout's consumer compatibility. **Unrun:** national production, other source regimes, resume qualification, alternate codecs and new scientific effects. Heartbeat remains paused. Stop at the Step 11 user-managed scope decision.
