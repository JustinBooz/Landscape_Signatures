# Cross-source regional exemplars and road adjudication

25 September 2026. This is an exploratory diagnostic following the frozen
second 96-photo joint-score test, not a promoted corpus mask. Code and exact
receipts are in `scripts/one_off/probe_cross_source_region_exemplars.py` and
`graph_pipeline/outputs_v2_vitl_regionfirst_f3_intact_20260925/within_image_joint_nuisance_holdout/cross_source_region_exemplars/`.
The first independently reviewed 96 photographs supply E/C regional-code
exemplars. The disjoint second 96 are queries. Frozen ViT-L 8×8 sparse codes
are decoded to 1,024-D; cosine similarity to eight distinct training photos
per class excludes the query capture source. The score is mean C similarity
minus mean E similarity. It uses human exemplars, so it is reproducible from
published label/provenance files but is not an unsupervised primary rule.

The exploratory score's equal-photo C-vs-E AUC across 35 genuinely mixed test
photographs is **0.980** (photo bootstrap 95% 0.959–0.994), compared with
**0.985** for the frozen atom-role score. Google has no mixed photo and
Commons only one in this test; this cannot certify those sources. Adding
positive exemplar score to the prior joint-risk ≥0.20 plus below-image-median
landscape-share candidate flags **203/395 C and 10/1,765 E** cells in mixed
photos. In 51 originally all-E photographs, it flags **71/3,264 E** cells;
in eight no-E photographs, **145/512 C**. All original labels and metrics
remain frozen despite the boundary errors identified below.

Exact archived neighboring frames of two road examples were recovered using
the registered `v2/temporal_road_apparatus_probe_20260925.md` selector. The
[sequence montage](../../graph_pipeline/outputs_v2_vitl_regionfirst_f3_intact_20260925/within_image_joint_nuisance_holdout/temporal_road_probe/sequence.jpg)
shows a paved street above a stationary dark windshield/dashboard strip in
the lowest 8×8 row. The exemplar intersection flags **cells 56–63** exactly
along that strip in target g9767227. The
[pano CH montage](../../graph_pipeline/outputs_v2_vitl_regionfirst_f3_intact_20260925/within_image_joint_nuisance_holdout/temporal_road_probe/pano_ch.jpg)
shows paved street and buildings above a visible vehicle bonnet/camera rig.
The intersection flags **56–61** on the rig and **50–52** on a road–rig
boundary; the latter three remain uncertain at this resolution. The first
reader had called both photographs wholly E. That reading is too broad at
the bottom edge, but the original test labels must not be silently changed.
The third clear road, Google g1226164, has no analogous camera band in the
reviewed original; the same intersection still flags **cell 53**, an exterior
road false exclusion. Thus cross-source exemplars substantially localize the
two Mapillary errors but do not make hard deletion safe. These cases cannot
be extrapolated to a national error rate.

An exhaustive post-score montage of the **17 originally all-E photos with
71 intersection flags** is receipted under
`.../cross_source_region_exemplars/all_e_flag_review/`. Direct inspection
shows that several frozen all-E labels missed localized nuisance: Commons
g8724932/g8741663/g8761153/g8764915 and Flickr g8877894 have dark enclosed
openings where flagged; Mapillary sequence g9418857/g9767227 has dashboard
bands; expansion g10295990 has a lower vehicle band and g11954372 an edge
intrusion. Other flagged cells remain valid exterior, including the Google
road g1226164 and expansion road g10140047; pano g3141051's lower meadow
also needs careful boundary review. Flickr g8967849 is a night-glare case,
not an interior. This is **post-hoc first-reader error analysis**, not a
second independent label set or a corrected precision estimate. The
photographs show both why the original 71 E flags overstate false deletion
and why no automated hard mask can yet be certified from that observation.

The photograph sequence is evidence about what is actually visible; its
metadata only selected nearby candidates. A forward road can retain similar
screen position across frames, so temporal persistence alone is not a
semantic nuisance label. The next necessary gate is an independent second
reader of flagged E/C boundaries across sources, especially paved-road and
apparatus overlaps, followed by a truly held-out threshold test. Until then,
retain all atoms within accepted exterior parts, mark boundary cells U, keep
roads in the primary arm, and reserve road suppression for a paired
sensitivity.

An exploratory same-screen pixel comparison of the exact neighboring photos
supports the visible distinction in the **sequence**: the median absolute
RGB change across its bottom 8×8 row is **0.022** on [0,1] pixels, versus
**0.055–0.150** in rows 3–5 as the street/buildings change. The analogous
pano CH rig is not so simple: bottom-row change is **0.104**, comparable to
road rows 4–6 (**0.092–0.107**), due to changing light/reflections and
scene motion. Thus temporal stability is corroboration for one apparatus
band, not a general camera-mask estimator or an exterior test.
