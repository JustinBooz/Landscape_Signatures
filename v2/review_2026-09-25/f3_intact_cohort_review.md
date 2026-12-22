# Exact-F3 intact cohort: independent 160-photo reading

25 September 2026. One reviewer read all eight contact sheets under
`graph_pipeline/outputs_v2_vitl_regionfirst_f3_intact_20260925/cohort_photo_audit/`.
The sample was frozen by a hash of the original row: 20 photographs per
source, disjoint from the previous candidate and region-first panels.
The `complete.json`, `selected.parquet` and `provenance.json` identify
every image UID, original row, archive member and source byte hash.
These photographs had valid ViT-L regions and zero high capture/tunnel
8×8 flags. No caption or geodata was used to select or read them.

The panels show that the zero-flag cohort is mostly **visibly exterior**,
including buildings, roads, rail, farms, forests, terrain and ski
infrastructure. Those built features are legitimate targets. At least
nine of the 160 have **no useful exterior evidence at the 8×8 review
scale** or are dominated by enclosure/obscuration; these are clear
counterexamples to interpreting zero flags as a clean-exterior
certificate. Borderline cases were left out of this lower bound.

| Source | Original global row | Visible reason |
|---|---:|---|
| Commons | 8765619 | Indoor studio portrait/costume against a backdrop |
| Commons | 8743120 | Open book pages, no photographed exterior |
| Flickr | 8904026 | Swans against sky, no exterior setting |
| Flickr | 8870603 | Kite against gray sky, no exterior setting |
| Flickr | 8877270 | Almost entirely gray sky with power lines |
| Flickr | 8921022 | Cloud and paraglider dominate; terrain obscured |
| Mapillary pano | 3114226 | Enclosed vehicle/cabin view, exterior only through a small window |
| Mapillary pano CH | 3484336 | Indoor museum display |
| Mapillary sequence | 9680570 | Dark enclosed road passage, distant opening only |

Additional **usable-but-mixed** examples show why a whole-photo Boolean
is inadequate even among the other 151: a foreground car at Apple
7045551; strong sun and vehicle foreground at Mapillary expansion
12535336; night/bonnet at expansion 14204710; rain at expansion
9997891; handlebar/helmet at Mapillary pano 3220810; glare at pano
3209049; a vehicle foreground at pano CH 4902349; and dashboard at
Mapillary sequence 9819948. In each, some eligible exterior remains.
Snow cover and overcast skies also appear; they are appearance to
characterize, not automatic reasons to reject visible terrain.

**Scope of inference.** Nine is a conservative count of plainly
inadequate photographs in this equal-source review, not a national
prevalence estimate or a per-cell false-negative rate. Twenty per
source is too small to certify each source. The sample's 5.6% clear
failure fraction and its mixed foregrounds mean the current zero-bit
rule cannot be promoted to a reliable clean-image selector. This
does not invalidate using the cohort to *explore* three-backbone axes,
provided their poles are checked photographically and selection shifts
are reported. The full 15.9M retained-part ViT-L arm still needs
cell-level adequacy evidence; this audit does not certify it.

**Atom-role follow-up (post hoc).** The already computed continuous
`uncertain` atom-response share is higher in the nine clear failures
than in most other panel images. At a cutoff of 0.17 noticed after
reading these photographs, it flags all nine failures and three other
images. In the older, disjoint 96-photo region-first panel it flags
two of three recorded failures and eight of 93 usable exterior views.
Thus it is a useful **review-ranking signal**, but neither complete nor
specific enough to serve as a hard admission rule. The role means
weak or under-powered geographic replication, not non-landscape
content; valid rare exteriors may also have high share. Exact joined
tables and computation are in `cohort_photo_audit/atom_role_diagnostic.json`
and `v2/f3_intact_atom_role_miss_diagnostic_20260925.md`.

The earlier, independently defined t05 tunnel/night-burden rule
excludes only one of these nine misses (the dark road passage),
while it excludes all three inadequate views in the previous
96-photo review. Combining its flag with uncertain share ≥0.17
places all 12 known failures across the two panels in a review queue,
but also places **20 usable exteriors** there. This is a promising
prioritization result, not a validated hard filter: one threshold
was noticed on the development photos, the review panels are small,
and excluding the 20 would discard legitimate environment content.
