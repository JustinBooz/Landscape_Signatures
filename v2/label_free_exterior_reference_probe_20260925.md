# Label-free cross-source exterior reference probe

Registered 25 September 2026 after the third blind part challenge revealed
that a single global atom-role threshold deletes paved exterior at night.
This exploratory arm asks whether actual ViT-L regional geometry can rescue
valid exterior parts without using a manually trained E/C classifier.

For each of eight capture sources, select 50 exact physical photographs by
a fixed global-row hash from valid 64-region frames with **zero old capture
or tunnel bits**, `mean_landscape` at or above the source median, and both
`mean_uncertain` and `mean_tunnel` at or below their source lower quartiles.
These boundaries come from the frozen deterministic modulo-100 source reference of
`exterior_part_third_challenge/selection_complete.json`; do not use any
reviewed photo labels or geodata. Exclude every previously selected direct
review photograph and enforce unique original sample keys. These are
numerically low-risk, **not photographically certified exterior**. Audit
their original pixels before interpreting a positive result.

Decode all 64 sparse ViT-L regional codes per selected photograph with the
fixed 32,768-to-1,024 SAE decoder and L2-normalize. For each cell in the
three reviewed part panels, find its 1,024 exact cosine-nearest reference
regions **outside the query capture source**; average the eight strongest
scores from distinct reference photographs. The reference selection and
vectors never use the query labels. Report threshold-free equal-photo E/C
rank, source spread, night-road and dashboard counterexamples, and overlap
with the old atom-role candidate. Do not promote a mask or tune a cutoff on
the third panel; a positive diagnostic needs a fourth prospective challenge.

Mechanical amendment before any result: the initial exact search retrieved
128 regions, which gave only seven distinct reference photographs for one
Flickr query cell and stopped without a result. Increase the exact candidate
list to 1,024 while still averaging the same eight distinct photographs.
The frozen 400-photo reference selection and all scores/labels are unchanged.
