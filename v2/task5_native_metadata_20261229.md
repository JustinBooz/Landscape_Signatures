# Step 5: native-encoder identity manifest

**29 December 2026. The identity preparation ran successfully; the protected target population and geographic folds remain unqualified.** This is a concrete preparation result within the continuous-versus-discrete prediction task, not completion of that experiment or the national five-family programme.

The pass saved a reusable, losslessly compressed manifest linking canonical views to their capture, dependence group, territory and exact rows in DINOv3-7B, AIM-7B and V-JEPA2. It accessed metadata, not embedding values or photographs. These are three encoders within the scene family, not three of the five representation families.

## What was actually materialized

| Measurement | Actual count |
|---|---:|
| Canonical supported views examined | 16,031,413 |
| Fit-track views in wholly training-territory groups, with known member locations | 6,668,286 |
| Distinct captures represented by those candidates | 3,865,750 |
| Distinct dependence groups represented | 738,700 |
| Candidate views with exact supported UID matches in all three native banks | 6,668,286 |
| Missing candidate UID in each bank | 0 |
| Candidate zero-vector / low-norm flags in each bank | 0 / 0 |
| Views admitted for native target access | 0: protection rule unresolved |

The cross-bank match covers the candidate population above, not every row of the 16,576,564-row native banks. Counts of captures and dependence groups are not counts of independent places. Support flags come from the retained manifests; this pass did not recompute vector norms.

The manifest preserves exact image UIDs, bank-specific row indices and within-file positions, source/crop/FOV provenance, usable-view masks, capture and group IDs, coordinates, recorded date/season, sequence/creator, development flags, territorial membership and distance to reserved territory. It separates `common_uid_supported` from `common_eligible`. Every protection/admission flag remains false. Its Parquet metadata and completion receipt explicitly close native target, feature and fold admission.

The artifact is **431,258,518 bytes** (431 MB), at:

`/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/step5_native_metadata_20261229/actual_v1_operation/run/membership.parquet`

Its SHA256 is `0b5651e272121c5cf8725ac81d5642678ba8a086f7710772d6d850c763f7a1af`. The adjacent `summary.json` is required for interpretation. Retained IDs, group distances and support allow later filtering without repeating the national UID joins. All original data remain unchanged.

## Why prediction eligibility is still closed

The [frozen metadata protocol](task5_native_target_metadata_protocol_20261229.json) inherits the territorial protection rule in [amendment §4.4](multilevel_axis_amendment_20261002.md#44-contiguous-geographic-challenge). That rule needs the geographic-training dependence radius, `b_geo`. The named receipts contain the separate national capture-track range of 4,096 m; the amendment explicitly disallows importing it as `b_geo`. The 2 km E3 validation buffer, 5 km diagnostic buffer and 10 m repeat-position limit serve other purposes.

The relevant geographic-training pilot was not present in the inspected bound sources. No radius was invented or chosen after inspecting outcomes. The official STL polygon source was located and its existing component bindings retained, but this pass did not perform the national point-to-type join, construct cell/type target units, evaluate geographic folds or measure model-design rank. Pure unit/fold helpers and generated tests are not execution of those national steps.

**Decision:** accept the reusable identity manifest. Keep native target extraction/aggregation and primary M0–M4 prediction unrun. The next scientific decision is how to establish the missing geographic-training dependence rule under the registered procedure, or explicitly select a descriptive scope that makes no independent spatial-transfer claim. Do not repeat the same receipt search or change the frozen buffer silently. After that decision, use this manifest for the remaining type/unit/fold preparation; new imagery and national re-encoding are not prerequisites.

## Review and actual cost

Sol Medium implemented the adapter and reports six passing generated checks, including a full miniature run with permuted bank rows. Luna High performed the bounded protection-source lookup; the coordinator recovered the official STL source that the lookup missed. Actual Claude Fable 5.2 reviewed the source and raised closure, identity, lineage and output-publication issues. Those were corrected before launch and the coordinator inspected the changed paths. Fable reviewed source, not the national numerical output.

A separate Sol Medium verifier streamed every output row and independently reproduced the view/capture/group counts and all closed protection flags. It also checked the first, middle and last output rows against the original and all three bank manifests: 12 exact UID/index/path checks passed. The samples demonstrate why bank-specific rows matter: the first candidate is row 2 in the original/DINO ledger but row 4 in AIM and V-JEPA2. This is not an exhaustive independent replay of every native join or a validation of geographic independence. The coordinator inspected the verifier and its receipt.

The verifier's first attempt stopped at an unnecessarily small 32 MiB decoded-row-group ceiling, not a numerical mismatch. That ceiling was replaced with available-RAM headroom under the user's resource instruction. One targeted retry passed in 21.166 s instrument wall / 21.160 s CPU, with 1,868,886,016 bytes peak RSS and 835,653,985 metered read bytes. These are instrument measurements, not independently measured whole-command times. The first attempt's full costs were not saved; its planned completed projections total approximately 344 MB plus footer reads. The failure is retained, and no third check was run.

Five metadata inputs matched their historical full-file hashes. The three native manifests received full current-byte baseline hashes, together with historical marker/footer checks and pre/post device, inode, size and time checks. A newly measured hash is not retroactive evidence of historical payload identity. Outputs were written under an incomplete suffix until final source checks, with the completion receipt published last.

| Resource | Measured actual pass |
|---|---:|
| Whole child command wall time | 63.027 s |
| Whole child CPU time | 56.617 s |
| Peak resident memory | 11,995,566,080 bytes / 11.17 GiB |
| Metered logical reads, including output hashing | 12,918,536,193 bytes |
| Physical reads during instrument measurement | 8,747,663,360 bytes |
| Native feature payload / GPU work | 0 / none |
| Actual attempts | 1; exit 0 |

The shared gate's startup and settling time are outside the child measurement. Fable's separate source review took 69.315 s and reported $0.71113 list-price usage; that is not an account-credit measurement. Root/Sol/Luna model costs were not measured here. A PROJ initialization warning came from the imported geospatial dependency; no geographic projection/type join was invoked, and no geographic result is claimed.

The user subsequently directed us to use the workstation's actual capacity, rather than arbitrary pilot ceilings. The machine snapshot showed 125 GiB physical RAM, about 100 GiB available and 24 logical CPUs. This pass had already started and completed within its original allowance, so no restart or larger allocation was needed. Its historical settings remain recorded honestly; future jobs follow the capacity/headroom rule now in [AGENTS.md](../AGENTS.md). Resource permission does not open protected outcomes or select an unattended successor.

Evidence root: `/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/step5_native_metadata_20261229/`. It holds the source-review disposition, exact admission, forecast, protection binding, operation wrapper and receipts. The [checkpoint](qualification_task5_native_metadata_checkpoint_20261229.json) indexes durable evidence. The heartbeat remains paused and no prediction or national-production successor is dispatched.
