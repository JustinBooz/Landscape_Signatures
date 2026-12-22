# Prospective intact-image review queue: photographic reading

25 September 2026. One reviewer read the eight completed contact sheets in
`graph_pipeline/outputs_v2_vitl_regionfirst_f3_intact_20260925/review_queue_validation/`.
The selector and thresholds were fixed before this independent sample was
drawn; `selected.parquet`, `provenance.json`, and `complete.json` bind all 192
exact original photographs to UID, global row, source, stratum and archive
bytes. Each source contributes 12 high-queue and 12 low-queue examples.
Built exterior, including paved roads and other infrastructure, counts as
useful exterior. An obscured or enclosed photograph with no useful exterior
at the 8×8 review scale is a clear failure. Borderline mixed photographs are
kept with the usable exteriors.

| Source | Clear failures among 12 high | Clear failures among 12 low |
|---|---:|---:|
| Apple | 1 | 0 |
| Commons | 7 | 0 |
| Flickr | 7 | 1 |
| Google | 1 | 0 |
| Mapillary expansion | 2 | 0 |
| Mapillary pano | 2 | 0 |
| Mapillary pano CH | 2 | 0 |
| Mapillary sequence | 3 | 0 |
| **Equal-source total** | **25 / 96** | **1 / 96** |

Clear high-queue failures, given by global row: Apple 8293017 (nearly
black); Commons 8768225 (indoor mechanical display), 8763979 (room),
8743119 (book), 8741094 (camera product photo), 8768268 (printer),
8772441 (people indoors), 8760855 (snail macro without an environment);
Flickr 8904025 (bird/flower macro without an environment), 8993464
(paint tubes), 8835142 (aircraft against sky), 8774673 (leaf macro),
8937489 (moon/sky), 8863750 (enclosed cave), 8867956 (document);
Google 1666518 (blank/dark); Mapillary expansion 10081233 (blank/dark)
and 14123034 (parking garage); Mapillary pano 3179507 (too dark to
read an environment) and 3095787 (enclosed cabin); Mapillary pano CH
4493989 (dark enclosed passage) and 4106583 (enclosed station/train
platform); Mapillary sequence 9334514 (dark enclosed vehicle/passage),
9140666 (severe motion blur) and 9708192 (bus interior). The sole
clear low-queue failure is Flickr 9002108, a sign close-up without a
useful exterior setting. The contact sheets should be reread at original
resolution for any disputed borderline case; this table intentionally
counts only clear failures.

The review queue is enriched for clear failures in **every source** (in
Flickr, seven high versus one low), but **71 of its 96 high-queue
photographs still show useful exterior**. Many are real night roads,
snowy terrain, urban streets or mountain views with foreground clutter.
Thus the combined atom-role/motif flag is a promising review priority,
not a hard exclusion rule. The equal-source, deliberately stratified
panel cannot estimate national failure prevalence, cell-level precision
or the number of landscape images a hard cutoff would lose. No caption
or geodata was used in the visual verdict.
