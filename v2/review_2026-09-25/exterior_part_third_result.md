# Third blind part challenge: the one-score mask fails its operating test

25 September 2026. A new source-balanced, five-stratum 80-photo panel was
selected by deterministic hash from 76 code shards, excluding prior direct
review rows. Exact archive members and hashes, blind source sheets, 80
numbered 8×8 grids and the pre-score first-reader 5,120-cell E/C/U labels
are receipted under
`graph_pipeline/outputs_v2_vitl_regionfirst_f3_intact_20260925/exterior_part_third_challenge/`.
There are **3,997 E, 991 C, 132 U** labeled cells; 22 photos have both E
and C, 42 are all E, 11 have no E. The panel is deliberately enriched by
atom evidence and is **not** a national prevalence estimate. A single
reader remains a limitation, particularly at mixed 8×8 boundaries.

The previously fixed role-score candidate (`capture + tunnel` mass ≥0.20
and landscape mass below the within-image median) gives equal-photo C/E
AUC **0.855** across 22 mixed photos, with a wide photo-bootstrap 95%
interval **0.715–0.984**. It flags **153/293 C** and **36/1,022 E** in
mixed photos, **14/2,688 E** in all-E photos and **126/698 C** in no-E
photos. The photo-bootstrap interval for mixed C suppression is
**0.307–0.816**, and for E loss **0.014–0.066**. These are selected-panel
counts, not corpus error rates. The old bits flag **136/293 C** and
**9/1,022 E** in mixed photos, **4/2,688 E** in all-E photos and
**83/698 C** in no-E photos. The score improves recall modestly at a
larger cost to valid exterior.

The decisive failure is *mechanistic*, not merely an unfavorable average.
In two Mapillary expansion night photographs (g12295294 and g12721670),
the black, unreadable majority has low nuisance-atom mass, while the small
visible exterior road strip has higher mass. Their C/E ranking AUCs are
**0.013** and **0.000**; the candidate flags **0/72 C** but **12/16 E**
across those two photographs. A third night road (Mapillary sequence
g9807279) has AUC **0.082** and flags **0/24 C** versus **7/28 E**.
Flickr g8879669 shows snow mountains through an enclosed cabin window;
its local ranking AUC is **0.964**, but no cell reaches the absolute
threshold, so **0/28 C** are flagged. These counterexamples expose both
missing visibility/enclosure mechanisms and the danger of a universal
atom-mass cutoff. Conversely, many daylight vehicle-hood cases rank and
localize well. The candidate therefore remains an evidence/review score,
**not a production exterior mask**.

The 14 flags in all-E photos include visibly valid road/field cells in
Google g517378 and g1476421 and tree-lined road in Mapillary pano g3196022;
one Flickr sunset road cell g8974061 is also flagged. This is direct
photographic counterevidence, not a post-hoc change to labels. A separate
appearance/visibility channel, enclosure-context channel and apparatus
part channel are needed. More threshold tuning on these 80 photographs
would spoil the prospective test; any new composite must be frozen and
tested on new images. Full-corpus ViT-L atom-role shares still have value
for ranking and uncertainty, and all atoms should be retained inside
accepted exterior parts.
