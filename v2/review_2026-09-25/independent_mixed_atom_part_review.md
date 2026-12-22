# Independent mixed-atom part challenge: photograph reading

25 September 2026. One reviewer examined all 16 source×atom cards (48
atom–photograph cases, 47 distinct originals) in
`graph_pipeline/outputs_v2_vitl_regionfirst_f3_intact_20260925/landscape_role_extremes/mixed_atom_independent_challenge/cards/`.
The source-balanced 4,096-photo candidate pool was fixed before the
earlier 192-photo mixed-atom review; the 48 cases were selected by the
registered coefficient rule with zero overlap. `selected.parquet`,
`support.csv`, `complete.json`, `render_complete.json` and per-shard
photo receipts preserve original global row, UID, archive member,
source-byte hash and response overlay. The overlay intensity is
normalized within each photograph, so compare *locations*, not red
intensity between photographs. These are prospective counterexamples,
not an unbiased national error-rate sample.

**Atom 1109.** All three Apple selections (global rows 6957406,
6954378, 7470051) place response on a visible vehicle bonnet at the
bottom of the frame. The selected Mapillary panoramic views likewise
include visible ego-vehicle foreground (3176486, 3088732, 3128522).
Yet the Google selections 988989 and 987001 visibly place their firing
cells on exterior path or road surface. In the Mapillary expansion
selections 14250462 and 14253887, a closer view and the saved
segmentation controls make a dark vehicle hood visible at the bottom;
the earlier interpretation of those cells as clear road-only
counterexamples is withdrawn.
The same atom also appears on a photographed laptop/display margin
(Commons 8721670) and on other non-landscape object or indoor
foregrounds. Thus neither **keep all 1109** nor **delete all 1109**
separates visible environment from capture/object effects. Its strong
source-frequency contrast is an exposure/capture clue, not a semantic
cell label. Some lower-edge cells remain visually ambiguous at 224 px;
they are not counted as confident bonnet or road cases.

**Atom 1404.** Many selected responses follow roads, paths and paved
places: Google 2769902/2762652/162504, Mapillary pano 3213858 and
Mapillary sequence 9339451 are clear examples. Commons 8767330 and
8735012 show response near exterior ground or possible path margins,
so the atom is broader than paved road. Flickr 8858932 shows a picnic-table/person
foreground and Mapillary expansion 10597204 includes a close vehicle
foreground alongside the exterior. These are polysemous or mixed
regions at the 8×8 scale. A globally excluded 1404 would remove
substantial valid ground-plane content; a globally admitted 1404 is
not a road-surface segmentation map.

This audit is a falsification of two proposed simple rules, not a
complete exterior classifier. The next candidate should use observed
cell context and explicit uncertainty, then be validated on further
independent sources, places and seasons. Existing whole-photo and
part-suppressed vectors remain sensitivity arms. The manually read
photographs are audit evidence only; the machine-runnable part rule
must not train on these verdicts and claim their same-panel accuracy.
