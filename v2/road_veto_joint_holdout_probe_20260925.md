# Exploratory road-preservation veto on the joint-score challenge

Registered 25 September 2026 **after** the second 96-photo cell labels
and joint-score results. This is a development probe, not independent
validation of a new mask. The pinned local Mask2Former Mapillary Vistas
checkpoint supplies per-pixel class proposals. Preserve its exact
snapshot hashes, original-image hashes and all 96 predicted class
maps. For every 8×8 ViT-L cell, compute the fraction of pixels called
`Road` (class 13), `Car Mount` (63), and `Ego Vehicle` (64). No
photographic truth is inferred solely from those predictions.

Question: can a *road* proposal veto false deletions by the fixed
joint atom score (capture-consistent plus tunnel-associated atom-mass
share) without protecting actual dashboards or tunnel interiors?
Evaluate the previously inspected score rule (joint score ≥0.20 and
below-image-median landscape share) with Road coverage veto at 0.5
and 0.8. Report counts of E, C and U cells suppressed by source and
scene type, including all-exterior and no-exterior photographs. Veto
only means **do not automatically suppress** a cell; it does not
certify that cell as exterior. Visually inspect the strongest retained
C cells and any remaining paved-road E losses. The threshold family
was chosen after prior panel findings and is exploratory. A fresh
source-stratified challenge would be needed before promotion.

Paved roads remain valid in the primary exterior generation; a
separate matched road-suppressed sensitivity is still planned.
