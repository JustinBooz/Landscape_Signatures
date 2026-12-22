# Prospective apparatus-component × atom 1109 transfer review

25 September 2026. The first attempted draw was voided before model
scoring or photo review because additive seed shifting selected adjacent
rows to the prior national panel. This review uses only the corrected,
SHA-256-salted **96-photo, eight-source, 86-shard** holdout under
`apparatus_atom_gate_transfer_independent/`. It has zero exact overlap
and zero rows within ten of the two previous national draws. The selection
and all exact-original archive hashes were frozen before the unchanged
segmenter and predeclared atom gate were scored.

The component rule nominated **15 photographs**. The fixed joint rule,
requiring positive stored ViT-L region-atom 1109 response in at least one
nominated cell, retained **14** and rejected one. Direct reading of the
five candidate-bearing source sheets, the other three source sheets and
six re-opened high-resolution originals gives the following conservative
interpretation:

| Source | Global rows | Joint-rule reading |
|---|---|---|
| Apple | 7646498 | Retained; visible self-vehicle bonnet |
| Mapillary expansion | 11534620, 12629876, 13129127, 13712409, 15245109, 15291665 | Retained; visible bonnet, dashboard or windscreen apparatus |
| Mapillary expansion | 13625617, 16116723 | Retained; visible bonnet/dashboard, but entire scene is an enclosed tunnel and would need separate interior exclusion |
| Mapillary pano | 3095211, 3179860 | Retained; large visible self-vehicle bonnet |
| Mapillary pano CH | 6143789 | Retained; small self-vehicle bonnet |
| Mapillary sequence | 9185043, 9683907 | Retained; dashboard/bonnet along lower edge |
| Mapillary pano | 3198522 | **Rejected**; a distinct parked car in the exterior scene, not the camera vehicle |

The rejected exterior car has **12 component-nominated cells** and
**zero** atom-1109 mass on them. It is a useful prospective counterexample
to the component-only rule. The 14 retained photos have positive mass
from **0.0287** to **6.0313** in nominated cells; small positive values
on pano bonnets show why a retrospectively chosen large absolute cutoff
would have erased some valid apparatus. The rule is still photo-level:
positive response in *one* nominated cell retains the entire connected
component. Cell-level boundaries and incidental co-activation require
further checking before suppression at corpus scale. In pano rows
**3095211** and **3179860**, only **1/20** and **2/11** nominated cells,
respectively, have positive 1109 response even though the photographed
components appear to be self-vehicle hoods. The gate therefore cannot
be described as independently verifying every cell it would suppress.

This is a narrow improvement in **candidate precision on reviewed photos**,
not an exterior classifier or a national error guarantee. The component
detector still misses other capture apparatus, and the joint cue does not
handle tunnel/building/vehicle interiors, rain, glare, sky or non-landscape
subjects. The holdout itself includes a Commons train-depot interior
(global row **8749733**) and a severely obscured Google mountain view
(global row **1246692**) with no apparatus nomination. These are reminders
that no one cue can define the clean corpus. Roads and exterior vehicles
remain admissible in the primary analysis.

Exact data: `selected.parquet`, `render_complete.json`,
`segmenter/complete.json`, `candidate/per_image.parquet`, and
`atom_gate/per_image.parquet` under the corrected output directory;
the 8 paired overlay sheets preserve the 8×8 boundaries. Registered
prospective method: `v2/apparatus_atom_gate_transfer_20260925.md`.
