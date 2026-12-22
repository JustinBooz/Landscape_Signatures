# Disjoint source-balanced apparatus-cue photo audit

25 September 2026. One reviewer inspected all eight original contact
sheets (96 exact photographs, 12 per source) and the corresponding
8×8 candidate overlays under
`graph_pipeline/outputs_v2_vitl_regionfirst_f3_intact_20260925/landscape_role_extremes/bottom_connected_holdout/`.
Selection was frozen by a source-stratified hash before photograph
rendering, segmenter scoring or review, with no overlap with the
previous 47-photo atom challenge or 192-photo role-extremes panel.
The selected UIDs, canonical tar members, source-image SHA-256,
review-image SHA-256, model snapshot, 224×224 class maps, component
coverages and output hashes are saved in the selection, render,
segmenter and candidate receipts. The panel shares the older
4,096-photo pool's four shards per source; it is not a national
prevalence sample.

The frozen bottom-connected rule found **14/96** photographs with a
candidate vehicle-class component, **13** of them with ≥50%-coverage
8×8 cells: **99 nominated cells** and **38 uncertain cells** overall.
Candidate photographs by source: Mapillary expansion **8/12**,
Mapillary pano **2/12**, Mapillary pano CH **3/12**, Mapillary sequence
**1/12**; Apple, Commons, Flickr and Google **0/12** each. All 13
photographs with nominated cells visibly contain vehicle or camera
foreground in the nominated lower part on the review sheets; no
clear exterior-only removal was observed at 224-pixel review scale.
Mapillary expansion rows **10596760, 10598005, 12258681 and 14250017**
were additionally checked against unresized, byte-identical archived
photographs under `candidate/highres/`; each shows a bonnet/hood at
the bottom. Row **15918619** contains a candidate component but no
≥50%-coverage cell, so it contributes no automatic suppression.
This is one-reviewer evidence about the selected photographs, not
cell-by-cell national precision or proof of perfect apparatus recall.

The candidate has visible **misses**. Mapillary pano rows **3124224**
(large dark bonnet), **3217611** (wheel/vehicle part) and **3210460**
(ski equipment) have apparatus near the edge but no nominated cell.
Mapillary pano CH **5552622** has a hood missed by the new cue. The
rule deliberately targets broad bottom-connected vehicle classes;
it does not address all capture equipment or the rest of an enclosed
tunnel. Mapillary sequence **9334894** has a nominated hood *inside*
a tunnel, whose remaining interior still requires a separate rule.
Night or cloud appearance is not itself a reason to discard visible
exterior.

**Exact comparison with the old region-first part index.** Across
all 96 × 64 cells, the old capture/tunnel bit union marks **138** cells;
the new cue marks **99**; **63** overlap, **36** are new-only and **75**
old-only. The new-only group includes eight bonnet cells each in
Mapillary expansion **12258681** and **14250017**, where the old mask
marked zero cells. The old-only group is heterogeneous: most of the
Mapillary sequence **9334894** tunnel interior is correctly marked
there, and old bits also catch some apparatus missed by the new cue.
But Google **161220** has an old-only bit on visible exterior road,
and Mapillary pano **3229597** has an old-only bit on exterior forest
ground. These are concrete preservation failures for a blanket union.
All **36 new-only cells** are on photographs in the existing
15,903,632-row region-first eligible cohort; they would alter pooled
ViT-L vectors in that cohort rather than only excluded tunnel images.
The excluded tunnel photo **9334894** contributes eight overlapping
candidate cells and 55 old-only cells, no new-only cells.
The [19 flagged-photo contrast](../../graph_pipeline/outputs_v2_vitl_regionfirst_f3_intact_20260925/landscape_role_extremes/bottom_connected_holdout/old_new_comparison/comparison_cards.jpg)
shows old-only blue, new-only red and overlap purple. Exact counts,
source strata and original rows are in `old_new_comparison/` under
the registered `v2/apparatus_mask_incremental_comparison_20260925.md`.

The bottom-connected cue is a credible **high-precision apparatus
nomination** in this source-balanced holdout, and it adds cells the
old atom-role threshold misses. It is not yet a certified corpus mask:
the segmenter is imported, the pool covers only four shards per
source, the two cues make different errors, and 8×8 cells can mix
bonnet and road near a boundary. Next validate on new shards/places
and quantify whether adding the cue while reviewing old-only cells
stabilizes axes and geography without deleting road, forest or other
exterior evidence. The audit verdicts are not training labels for a
new classifier.
