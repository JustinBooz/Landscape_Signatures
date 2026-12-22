# Blind all-source part validation: region-atom ranking transfers

25 September 2026. The 96-row panel was frozen across all 2,028 code
shards before photographs or new atom scores were read. Its exact archived
originals, 96 numbered grids, and hash-ordered blind sheets have receipts
under `graph_pipeline/outputs_v2_vitl_regionfirst_f3_intact_20260925/within_image_atom_validation/`.
One reviewer then labeled **6,144** numbered cells on the images without
atom, caption, place, old-bit or segmentation overlays: **4,565 visible
exterior**, **1,426 nuisance/non-environmental**, and **153 uncertain**.
Forty-three photographs contain both E and C; Google contributes only two
such photos and therefore does not meet the registered three-photo
source-transfer condition. The labels and reasons are in
`cell_labels/labels.json`; `cell_labels/complete.json` and
`rank_evaluation/complete.json` bind the labels to exact original UIDs and
stored region codes. This remains a one-reviewer, stratified challenge,
not population sampling or an automatic mask certificate.

The predeclared equal-photo ranking evaluation (AUC for a higher score
indicating **exterior**) gives:

| Region evidence | Mean AUC across 43 mixed photos | Photograph-bootstrap 95% | Interpretation |
|---|---:|---:|---|
| Landscape-consistent atom mass share | **0.951** | 0.924–0.971 | Exterior-directed; clears registered ≥0.80 ranking gate |
| Capture-consistent atom mass share | **0.056** | 0.017–0.105 | Nuisance-directed; clears registered ≤0.20 ranking gate |
| Cross-source place-repeatability gap | 0.839 | 0.786–0.888 | Geographic replication helps, but is not a visual verdict |
| STL gain conditional on source | 0.757 | 0.701–0.806 | Useful but weaker here |
| Source gain conditional on STL | 0.177 | 0.112–0.248 | Nuisance-directed, with material source variation |

The two atom-role ranking gates pass on the **selected mixed-photo
challenge** without fitting a classifier or using captions as labels.
Landscape-mass mean AUC by source is 0.973 Apple (5 mixed photos),
0.877 Commons (4), 0.986 Flickr (4), 0.986 Google (**2**, unvalidated),
0.976 Mapillary expansion (6), 0.902 Mapillary pano (9), 0.962
Mapillary pano CH (6) and 0.979 Mapillary sequence (7). The capture
score is weaker on Commons (exterior AUC **0.327**), above the overall
≤0.20 target and a real source-specific warning. The weakest individual
landscape result is Mapillary pano global row **3094973**, AUC **0.530**;
Commons train-window **8731300** and train/portal **8766524** are about
**0.79**. Those photographs should be checked as diagnostic
counterexamples. Their original blind labels must remain frozen; any
post-score high-resolution adjudication is a separately reported
sensitivity, not a retroactive improvement to this validation.

The old capture/tunnel bit rule shows why strong ranking does **not**
mean adequate suppression. Across this deliberately stratified panel,
it flags **26/4,565 exterior cells** and misses **1,010/1,426 nuisance
cells**. Restricting to the 43 mixed photos, it flags **9/2,261 exterior
cells** and misses **154/338 nuisance cells**. These are challenge-set
counts, not national error rates. Fully enclosed interiors and other
whole-photo failures make the all-photo miss count much larger than the
mixed-photo miss count. They require scene-level exterior-sufficiency
evidence; a relative within-image rank cannot rescue an image in which
no exterior is visible. Likewise, a severe defocus case in the panel
has high landscape-atom mass despite no readable exterior, showing why
visibility/obscuration is a separate axis of evidence.

The defensible next method is **two-stage**: assess whether any readable
exterior is present, then use relative region-atom evidence to prioritize
exterior versus nuisance parts within mixed images. Keep ambiguous cells
uncertain, and test candidate operating points on new exact photographs
for both error directions. Atom mass, geographic replication and source
transfer are strong *rankers* here, not proof that an individual 8×8 code
contains only exterior. The finer-boundary apparatus errors in
`apparatus_gate_cell_boundary_review.md` still apply. A full ViT-L
geometry/region/axis rerun should use a frozen, independently checked
mask generation and report sensitivity to plausible boundaries.

## Exploratory operating curve, after unlocking labels

`scripts/one_off/explore_within_image_rank_curve.py` records a
reproducible quantile sweep on the 43 mixed photographs. It is
**post-hoc threshold development**, not a held-out mask test. At a
within-image top-10% capture-share rule added to the old bits,
**251/338 C** cells are nominated, against **50/2,261 E** cells and
23/153 uncertain cells. The old bits alone nominate **184/338 C** and
**9/2,261 E**. A top-20% addition nominates **298/338 C** but also
**188/2,261 E**. The error cost rises quickly as the quantile expands.
At the 10% illustrative point, Commons loses **14/207 E** yet finds
only **14/29 C** in its mixed photos; Flickr loses **6/207 E** and
finds **24/41 C**. These source/scene differences rule out promoting a
single quantile from this panel. The full sweep and by-source counts
are in `rank_evaluation/operating_curve/curve.csv` with a receipt.
The candidate must be revised around the actual confound mechanisms
and tested on new photographs before use in the national generation.
