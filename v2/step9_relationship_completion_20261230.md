# Step 9: complete panorama relationship measurements and results

30 December 2026. **The retained-panorama relationship experiment is complete: all 414 panoramas now have eight measured views, and all 7,917 original two-place/two-visit comparisons can be evaluated.** The original strict subset had only 56 complete panoramas and nine comparisons. The completed result supports descriptive, column-specific repeat-place structure, with measured crop-grid sensitivity and unmeasured influence from surrounding image context. It does not certify the whole relationship family as heading-invariant.

[All columns, every stratum and every development quartet](step9_relationship_completion_tables_20261230.md) · [Frozen protocol](step9_relationship_completion_protocol_20261230.md) · [Evidence checkpoint](qualification_step9_relationship_completion_checkpoint_20261230.json) · [Five-family handoff](step9_five_family_handoff_20261230.md).

## Why there were so few, and what was completed

All 414 panoramas had passed the photographic eligibility review. The loss arose later: the teacher rejected an entire view if more than eight of its 64 atom-role cells were uncertain, even when many other cells were exterior-consistent. Every one of the 1,247 rejected repeat views retained 33–55 exterior-consistent cells (median 51). The uncertain classification did not establish that the photograph was a tunnel or otherwise invalid.

A separately versioned measurement now measures relationships **among the original exterior-supported native patches, within full-image context**. It preserves every original E/C/U/invalid mask and the existing native-patch support threshold. Uncertain cells were not reclassified. Existing measured results are referenced in place; missing results were saved separately. The ViT and depth model still see the full face, including uncertain or capture-related regions, so this is not an isolated-exterior or confound-free measurement.

| Population | Existing measured faces reused | Missing faces completed | Final coverage |
|---|---:|---:|---|
| Repeat panel | 2,065 | 1,247 | 414 panoramas × eight views; all 15 scalar means defined |
| Crop-phase control | 1,089 | 447 | 48 panoramas × two resolutions × four four-view phases |

Each panorama estimator averages eight face means equally. Original 90° renderings, decoded pixels, model weights, dictionaries, camera fields and precision are preserved. The development comparison uses two complete eight-view layouts: 0°/45° versus 22.5°/67.5°. No heading metadata is used to align photographs, no cross-face edge is invented, and no unavailable relationship is filled with a zero. The fixed signed readouts retain their registered zero category for an observed indeterminate order, distinct from an unavailable relation.

## What the repeat experiment found

The contrast is **C = (iA − jA)(iB − jB)**: it asks whether two places retain their ordering for a given scalar across visits. A positive average supports persistent differentiation for that statistic in this sampled population. It does not establish that the statistic supplies information beyond content, that it has a named landscape meaning, or that every visit pair is stable.

The same-calendar-month primary comparison covers one area and September 2014 versus September 2022: 753 overlapping quartets involving 61 captures, or 179 quartets involving 58 captures with the frozen greedy pairing. The other-month arm covers 16 date-pair strata in three areas: 7,164 quartets involving all 414 captures, or 2,008 quartets involving 409 captures with greedy pairing. Repeat offsets are at most 10 m and between-place separations 100–500 m. All observations are Google panoramas; these are not independent national or cross-provider replications.

Other-month summaries weight date pairs equally within each area and then areas equally. Twelve of the thirteen nonredundant statistics have positive other-month aggregate contrasts under both pair selections; ten remain positive in each of the three areas under both selections. These correlated columns are not independent votes or significance tests. The primary comparison is positive for twelve of thirteen columns using all quartets and eleven using greedy pairing. Its unweighted elevation contrast changes sign under greedy pairing, and its attention-weighted target elevation contrast is slightly negative under both selections.

The table gives **C divided by the corresponding mean within-visit between-place squared difference** so different units can be read together. This is a display of the reported means, not variance explained, a fitted effect, a p-value or a new qualification threshold. Raw contrasts and all three distances are in the complete tables.

| Statistic | Primary all | Primary greedy | Other-month all | Other-month greedy | Crop-phase ratio at 1024 | Per-quartet crop result |
|---|---:|---:|---:|---:|---:|---|
| angular_separation_rad | 0.378 | 0.392 | 0.166 | 0.194 | 0.331 | mixed |
| source_elevation_rad | 0.033 | -0.080 | 0.178 | 0.217 | 0.102 | below 1 in all 12 |
| cos_delta_azimuth | 0.328 | 0.444 | 0.431 | 0.426 | 0.488 | mixed |
| attention | 0.298 | 0.524 | 0.264 | 0.301 | 0.199 | mixed |
| attention_x_angular_separation | 0.364 | 0.567 | 0.244 | 0.238 | 0.238 | mixed |
| attention_x_source_elevation | 0.233 | 0.216 | 0.266 | 0.293 | 0.121 | below 1 in all 12 |
| attention_x_target_elevation | -0.002 | -0.010 | 0.435 | 0.472 | 0.133 | below 1 in all 12 |
| attention_x_cos_delta_azimuth | 0.361 | 0.532 | 0.323 | 0.378 | 0.242 | mixed |
| attention_x_sin_delta_azimuth | 0.141 | 0.038 | -0.054 | -0.038 | 0.750 | mixed |
| touch_fraction | 0.527 | 0.608 | 0.387 | 0.416 | 0.374 | mixed |
| attention_x_touch | 0.341 | 0.515 | 0.318 | 0.361 | 0.289 | mixed |
| depth_order_x_sin_delta_azimuth | 0.323 | 0.600 | 0.115 | 0.143 | 0.913 | mixed |
| occlusion_order_x_sin_delta_azimuth | 0.241 | 0.387 | 0.007 | 0.009 | 1.039 | mixed |

Unweighted sine is algebraically zero and unweighted target elevation duplicates source elevation. Both remain in the full audit tables but are not counted among the thirteen. Attention-weighted source and target elevations are distinct.

## What the crop-phase control permits us to say

The crop-phase ratio compares the mean squared displacement caused by changing the eight-view grid against same-visit between-place variation measured separately within each layout. The reference deliberately does not add cross-layout differences to its denominator. Each resolution uses all twelve development quartets; the original actual separations are preserved, including one at 536.83 m.

At source panorama width 1024, only three nonredundant statistics are below ratio one in every development quartet: source elevation, attention-weighted source elevation and attention-weighted target elevation. The other ten have mixed per-quartet outcomes. Twelve of thirteen aggregate ratios are below one, but the occlusion-order summary is slightly above it (1.039). At width 512, all thirteen have mixed per-quartet outcomes; occlusion is again the largest aggregate ratio (1.420).

Thus averaging overlapping views reduces some grid effects, but the results **do not demonstrate general orientation invariance**. The three more consistent columns all concern elevation, which a yaw change does not directly rotate into another vertical coordinate; this control gives them a structural advantage. Even those columns are not certified against arbitrary physical yaw, pitch, roll or other acquisition changes. A positive repeat contrast and a favorable aggregate phase ratio must not erase an unfavorable quartet or a weak primary result. Eight columns have positive signs across both arms, both selections and every other-month area; only attention-weighted source elevation also stays below phase ratio one in all twelve 1024-width development quartets. This is a descriptive intersection of the published results, not a newly registered joint test or a qualification of that column.

Complete view coverage also does not mean every part relation is known. Across the repeat panel, 46.9% of possible directed depth relations and 64.5% of occlusion relations are unavailable. Those unavailable relations remain excluded from the relevant face means, with explicit denominators and categories. Occlusion shows no consistent other-month recurrence: its aggregate contrast is only 0.0066–0.0092 of within-visit spread, with negative signs in two of three areas under all-quartet pairing and one under greedy pairing. Only 10,250 of 185,472 possible directed relations (5.5%) report an occlusion; most observed relations report none, and 64.5% are unavailable. Together with its grid sensitivity, this precludes presenting it as a robust general place descriptor on this evidence.

The old strict-56 values and their nine all/five greedy quartets reproduce unchanged. Their comparison with the full panel is a **population-selection sensitivity**, not a causal effect of the new admission policy.

## Checks, resources and procedural limits

The prospectively chosen three-unit replay passed exact mask, label, integer/category and shape checks, plus floating comparisons at rtol 1e-5 and atol 1e-6, between the strict rerun, its archive and the new policy on already measured faces. An initial comparison failed because JSON serializes integer layer keys as strings; one diagnosed serialization correction and retry passed without changing numerical tolerances. Every processed four-face batch matched its original masks. All newly saved labels stay inside the original exterior-supported native patches.

Independent checks covered all development/repeat mask and identity joins, face-to-four-to-eight means and denominators, sixteen independently reconstructed graph fixtures per panel, all 360 development column/quartet calculations, all 151,560 repeat column/quartet calculations, their distance identity, all 34 stratum/selection summaries, date/area weights and the unchanged strict subset. The development role supplement also checked all 24 quartet/resolution rows against the frozen role bindings. Streaming integrity checks covered all new teacher outputs and all reused graph inputs: 1.177 GB for development and 3.058 GB for repeat. Physical disk reads and cache effects are not fully metered.

The development checker had two startup defects and then passed on a third invocation before the worker escalated the second failure. That was a retry-procedure breach, separately recorded from the numerical result. Its exact successful source version was not hashed before a later integrity amendment; no byte-exact historical checker snapshot is claimed. The successful arithmetic report was preserved, and a separate integrity/role supplement was added without replaying that arithmetic. The final checker source was frozen before the first repeat check, which passed. This provenance limitation is explicit in the checkpoint and attempt history.

New extraction took 217.6 seconds for development and 632.9 seconds for the repeat panel on the RTX 4090, plus the replay and admission waits. Peak host RAM was about 6.1 GiB. The two CPU readouts took 2.40 and 6.77 seconds, each run once; the independent repeat check took 5.02 seconds. New measurement files occupy 3.439 GB, and the evidence directory occupied about 3.574 GB before final reporting. No source data were deleted, old measurements overwritten, precision reduced, new imagery collected or paid compute used.

Claude Fable supplied the bounded design opinion and final interpretation review in the saved session. The final review checked the supplied sign/count summaries and strengthened the distinction between measured crop sensitivity and unmeasured context effects. We did not adopt its wording “consistently insensitive” or infer independent replication from the date-pair count. Its reviews are advisory, distinct from the independent numerical checks. Reported list-price estimates were USD 0.373 and USD 0.649; actual account charges are unknown. Dispatch, session, opinion and disposition receipts are retained.

## Five-family handoff and stopping point

This finishes the selected relationship completion experiment. Existing dense, sparse, positional/configuration and native-attention results remain valid at their recorded scopes. The relationship family now has a complete retained-population readout with positive descriptive recurrence for several statistics and explicit crop/context/missing-relation qualifications. It is no longer restricted to the original 56-panorama selection.

October’s accepted contribution of configuration to scene reconstruction stands. The separate question of incremental panorama place information beyond an adequate content description remains unresolved, as do exact-instrument cross-provider/cross-encoder transfer and national five-family production. The current result does not reset the prior embedding work or launch those tasks. No successor experiment, mapping work or heartbeat is started here.

Evidence root: `/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/step9_relationship_completion_20261230/`.
