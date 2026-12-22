# Third source-balanced exterior-part challenge

Registered 25 September 2026 before selection or photographic reading. This
is a **new** exact-original challenge disjoint from the two 96-photo part
panels and all existing direct-review exclusions used by the first selector.
It tests the already stated candidate `joint nuisance mass >= 0.20` AND
`landscape atom mass below the image median`, the old part bits, and the
whole-view sufficiency cue. No previously inspected photograph may enter.

Select **80 photographs, ten per each of eight capture sources** from the
complete pre-existing ViT-L frame-summary shards. Quantile boundaries are
computed per source on a deterministic hash-modulo-100 sample, using only
numerical atom-role summaries and valid 8×8 status. Five disjoint strata
receive two photographs per source, in this priority:

1. `capture_high_landscape`: upper-decile `q90_capture`, at or above the
   source median `mean_landscape`;
2. `capture_low_landscape`: upper-decile `q90_capture`, below that median;
3. `tunnel`: upper-five-percent `mean_tunnel`;
4. `uncertain`: upper-five-percent `mean_uncertain`;
5. `low_risk`: below source lower quartile for `q90_capture`, `mean_tunnel`
   and `mean_uncertain`.

Choose by a fixed 64-bit hash of original global row, with distinct code
shards within each source/stratum, at least 10 rows from prior reviewed
rows and at least 1,000 original rows between selected photographs in one
source. Exclude known selected rows and sample keys. Do not change strata
or redraw after viewing images; if a quota is unavailable, record failure.
Freeze exact UID, archive member, source hash, review-image hash, original
global row and code-shard mapping. Render blind original-photo sheets and
numbered 8×8 grids without showing candidate scores or stratum.

Photographic adjudication will record E (visible exterior including road,
built environment, agriculture and nature), C (enclosed interior, capture
apparatus or image-only contamination), and U (mixed boundary/unreadable)
for each part, plus whole-view exterior sufficiency and appearance notes.
The first two panels were already seen and provide development evidence;
this third panel is the prospective operating test. The selection is
source/score stratified and does **not** estimate national prevalence.
Success requires separately reported false removal of valid E, residual C,
source variation and road/apparatus boundaries, not just a pooled AUC.
No threshold may be retuned on the third labels and then called tested.

Preselection clarification: the originally drafted modulo-1000 reference
would have yielded only about 59 Commons photographs in a metadata-only
count. Before any selector implementation or photographs were viewed, it
was widened to modulo-100 for more stable source-specific quantiles. No
stratum definition or operating rule changed.
