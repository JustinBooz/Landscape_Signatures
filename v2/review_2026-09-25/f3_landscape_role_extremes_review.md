# Independent landscape-role extreme photographs

25 September 2026. One reviewer read all eight contact sheets under
`graph_pipeline/outputs_v2_vitl_regionfirst_f3_intact_20260925/landscape_role_extremes/`.
The selector was frozen before drawing these 192 exact originals: within
each source, 12 from the bottom and 12 from the top decile of the
existing `q90_landscape` regional atom-response share, after excluding
all earlier photo panels. `selected.parquet`, `cohort_counts.json`,
`provenance.json` and `complete.json` give exact UID, original row,
threshold, archive member and image-byte provenance. This is a
source-balanced extreme contrast, not a population sample.

The criterion is **useful visible exterior environment** at the contact
sheet/8×8 scale, including built exteriors, roads and their paved
surfaces, infrastructure, fields, water, vegetation and terrain. A
mixed view remains usable when some exterior is visible. Only plainly
enclosed, object-only or unusably obscured photos enter the following
conservative failure count; borderline photos stay among usable/mixed.

| Source | Clear failures / 12 low | Clear failures / 12 high |
|---|---:|---:|
| Apple | 1 | 0 |
| Commons | 5 | 0 |
| Flickr | 6 | 0 |
| Google | 0 | 0 |
| Mapillary expansion | 0 | 0 |
| Mapillary pano | 1 | 0 |
| Mapillary pano CH | 2 | 0 |
| Mapillary sequence | 0 | 0 |
| **Equal-source extreme panel** | **15 / 96** | **0 / 96** |

Clear low-score failures by original global row: Apple **7744165**
(featureless/noisy frame); Commons **8770700** (balls/object display),
**8760302** (indoor relic/display), **8752875** (church interior),
**8761259** (indoor chairs), **8747424** (stained glass interior);
Flickr **8914688** (person/event backdrop), **9001470** (event
schedule), **8889486** (moon and almost entirely dark sky), **8970717**
(isolated leaf), **8962996** (church interior), **8814265** (vehicle
interior); Mapillary pano **3230673** (truck in enclosed rock passage);
Mapillary pano CH **5202963** (dark enclosed road passage), **4147017**
(truck inside building/structure). Photographs such as the road marking
in Commons **8716702**, the snowfield in Mapillary pano **3127282**,
the road/noise barrier in Mapillary pano CH **4723876**, and the rainy
road in Mapillary sequence **9616484** are **valid exterior** despite
low landscape-role share. Other low-score Google and Mapillary views
show fields, settlements, paved roads, mountain slopes and outdoor
infrastructure. At least **81/96 low-score photos remain useful or
mixed exterior**, so deleting the low decile would clearly remove
substantial target content in this deliberately balanced panel.

The role score appears to prioritize some non-environmental UGC and
enclosed images for review, but it is strongly conditioned by capture
source and view composition. High-score images are all visibly
exterior in this small panel; that does not certify the top decile of
the corpus. The 10th-percentile value ranges from 0.8047 in Flickr to
0.8921 in Apple, and 90th-percentile values are about 0.93–0.94.
Neither a national nor source-specific threshold is adopted. This
panel cannot estimate national error rates or precision of an 8×8
mask; image-level review does not certify each retained cell. No
caption or geodata determined these visual judgments.

**Post-hoc scene-atom cross-check.** Exact global-row joins into the
current 7B scene-code CSR show that scene atom 49 fires in 11/15 clear
failures, but also 18/81 usable low-score exteriors and 0/96
high-score exteriors. Its low-score exteriors include an aerial field
and a road marking. This is a selected-panel association discovered
after the photographs were read; the atom is not an interior class,
an independent validator or a basis for exclusion. It illustrates
why the scene/region joint index should retain photographic
counterexamples and source strata.
