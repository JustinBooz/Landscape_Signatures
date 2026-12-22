# Fourth challenge: score-blind photograph and 8×8 cell read

The fourth panel was selected from 80 distinct ViT-L code shards, ten exact
archived photographs per each of eight capture sources, disjoint from the
third reviewed panel. A pre-label selector amendment retained one example
of each numerical atom stratum per source; the remaining five per source
were taken in frozen hash order. `capture_high_landscape` had only one
eligible Mapillary pano photograph after the exclusion rules. The
selection and exact-photo/render hashes are recorded in
`.../exterior_part_fourth_challenge/{selection_complete.json,render_complete.json}`.

I read the eight original-photo source sheets and numbered 8×8 grids
without viewing the 200-reference similarity, atom-role score, old bit
mask or any candidate evaluation on these photographs. The explicit
one-reader E/C/U judgments in
`scripts/one_off/compile_exterior_part_fourth_labels.py` were compiled
and hashed before any score join. The counts are **3,821 E, 1,201 C,
98 U** among 5,120 cells: **37 wholly E**, **29 mixed**, and **14 with
no E** under this 8×8 reading. Each source contributes ten photographs;
the actual five-stratum counts by source are frozen in the selector
receipt. These are deliberately score-stratified samples, not national
prevalence estimates. There is only one reader; ambiguous mixed
boundaries were assigned U, and these labels are evidence for a
prospective *ranking* test, not a full semantic ground truth.

The visual scope includes outdoor roads, buildings, fields, winter
slopes, vegetation and outdoor objects. A road inside a tunnel remains
an enclosed interior; a road in open air remains E. Helmet, dashboard,
vehicle roof and camera mount portions of mixed exterior photographs
are C or U. The ski-lift cabin window is mixed, with readable exterior
snow cells and an interior frame. The nearly uniform dark or blurred
frames are C only where no exterior content is recoverable. Weather and
snow alone were not treated as C.

This document and the label receipt precede opening fourth-panel scores.
