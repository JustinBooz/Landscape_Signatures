# Prospective joint nuisance score: ranking succeeds, hard masking fails

25 September 2026. The preregistered second 96-photo panel is disjoint
from the first and spans eight sources and 91 code shards. Exact
archived originals and 8×8 grids were read before any atom-score join.
One reviewer assigned **5,152 exterior (E), 907 nuisance (C), and 85
uncertain (U)** cells; **35** photos contain both E and C. The coarse
photo screen remains separately frozen. The labels, source joins,
input-code receipts and results are under
`graph_pipeline/outputs_v2_vitl_regionfirst_f3_intact_20260925/within_image_joint_nuisance_holdout/`.
The panel is selected by source and old-bit stratum, so none of these
cell proportions is a national prevalence estimate. Labels have one
reader; the planned second-reader boundary audit remains outstanding.

The **frozen candidate** (capture-consistent plus tunnel-associated
atom-mass share) ranks C above E within mixed photos with equal-photo
AUC **0.985**, photo-cluster bootstrap 95% **0.972–0.994**. It passes
the registered overall ≥0.80 gate; every source with at least three
mixed photos exceeds the registered 0.70 source floor (lowest: Flickr,
three photos, **0.916**). Google has **zero** mixed photos and Commons
only **one**, so those sources are not independently validated for
within-photo ranking by this panel. The prior panel's AUC 0.975 was
development evidence, not part of this prospective estimate.

The predeclared threshold family exposes a different outcome. At
joint score ≥0.20 **and** below-image-median landscape share, the rule
marks **211/395 C** and **24/1,765 E** cells in mixed photos. It also
marks **127/3,264 valid E** cells in wholly exterior photos and only
**152/512 C** cells in no-exterior photos. Loosening to ≥0.10 marks
**332/395 C** but **83/1,765 E** in mixed photos and **312/3,264 E**
in wholly exterior photos. The old bits alone mark **170/395 C** and
**8/1,765 E** in mixed photos, while also marking **85/3,264 E** in
wholly exterior photos. These counts are selected-panel cell costs,
not national error rates; neither rule is promoted to a corpus mask.

The strongest false deletions are scientifically material. Google
row **1226164** and Mapillary rows **4976544** and **9767227** depict
clearly visible paved streets/roads. The ≥0.20 rule would delete
**12, 10, and 9** exterior cells respectively, largely road surface.
The marked cells are driven mainly by *capture-consistent* atom share
(means **0.230, 0.300, 0.337**), not by tunnel atoms. This role name
describes a corpus-level association, not a semantic guarantee about
each occurrence. The existing global atom filter removes **14.2%,
11.4%, and 13.8%** of code activation mass from the exterior cells of
these three photographs. That is direct evidence that atom deletion
can erase legitimate roads even in an entirely exterior image.

A post-score inspection also found a first-reader omission: Commons
row **8741663**, initially labeled wholly E, shows a dark tunnel
opening in cells around 24–28 and 32–35. Its 13 marked cells cannot
all be counted as exterior loss. The frozen first-reader labels and
their registered metric are **not edited** after viewing the score;
this example is reserved for separate adjudication. The other road
examples above remain clear exterior counterexamples. Any claim of
part-mask precision needs independent adjudication of boundaries,
not retrospective repair of a favorable metric.

An exact-code mechanical pilot on the same held-out photographs
retained **all 32,768 ViT-L atoms inside E cells** rather than globally
dropping atom roles. Full-cell all-atom SAE reconstruction is a median
**8.85°** from the stored full-image ViT-L vector across 96 photos;
that decoder gap is a real representation limit. In 35 mixed photos,
E-only versus full-cell decoded vectors differ by median **7.17°**
(90th percentile **15.77°**). Including U cells shifts E-only by
median **2.11°** (90th **4.46°**). The median share of E-cell code
mass excluded by the old global atom filter is **7.0%** across photos.
These are pilot mechanics under manual cell labels, not a clean-corpus
geometry result; all region tokens still saw the original full image.

An exploratory independent road-class veto was tested afterward using
the locally pinned Mapillary Vistas Mask2Former checkpoint with the
**slow** image processor explicitly fixed. On the same score ≥0.20
candidate, vetoing cells with at least 50% model `Road` coverage
reduces marked E in wholly exterior photos from **127 to 71** and in
mixed photos from **24 to 7**, while marked C in mixed photos falls
from **211 to 200**. The remaining false deletions are not a minor
boundary problem: for the marked cells of Google row 1226164 the model
calls **88% Road**, but it calls the visibly paved-road cells of
Mapillary pano CH row 4976544 **73% Ego Vehicle** and Mapillary
sequence row 9767227 **93% Ego Vehicle**. Conversely, the dashboard
cells marked in Mapillary expansion row 14734402 are **51% Road**.
Thus a Road veto only partially protects pavement and also preserves
some apparatus. This imported class map is a diagnostic, not a
cross-source exterior certificate or a route to promoting the hard
mask. Pinned-map receipts and the class/cell curve are under
`.../within_image_joint_nuisance_holdout/road_veto_probe/`.

The consequent primary design is **part selection with all atom
responses retained in accepted exterior parts**, not an atom-role
deletion. Role scores nominate parts for review. Clear interiors and
apparatus are suppressed only where the part boundary is supported;
roads stay in the primary arm. Ambiguous cells remain U and enter
paired lower/upper sensitivity. A separate road-suppressed arm can test
whether pavement dominates axes, provided its mixed road/sidewalk and
road/building boundaries are independently validated. Scene-level
exterior sufficiency and visibility still need a distinct gate so an
entirely enclosed or unreadable image is not “rescued” by relative
within-photo ranks. The full geometry, region, axis and language
rerun remains pending that generation.
