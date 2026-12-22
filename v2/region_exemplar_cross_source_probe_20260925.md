# Cross-source ViT-L region-exemplar probe

Registered 25 September 2026 after both exact-photo 96-image panels
were visually labeled and the global atom-role mask failed on paved
roads, but **before computing this nearest-exemplar score**. This is
an exploratory diagnostic, not a prospectively blind mask test.
The first 96-photo panel supplies published E/C/U cell labels and
exemplar region codes; the disjoint second panel is the evaluation
set. For each 8×8 cell, decode its frozen ViT-L sparse region code
through the pinned SAE decoder, L2-normalize the 1,024-D vector,
and compare it only with first-panel E and C cells from **different
capture sources**. U cells never train either class.

Use exact cosine search. For each class take the top eight similarities
from **eight distinct training photographs**, retrieving up to 512
neighbors to enforce that image diversity. Score nuisance as mean
of the eight C similarities minus mean of the eight E similarities.
The comparison is symmetric in E and C; no source, coordinate, STL,
caption, word, position or old bit enters the score. If eight
distinct photos are unavailable for either class/source exclusion,
stop rather than relax the rule. Freeze `k=8` and the no-same-source
condition before reading test scores. Identity receipts must match
global row, UID and region-code shard.

Evaluate equal-photo C-ranking AUC on genuinely mixed test photos,
source-specific AUC where at least three mixed photos exist, and
false nuisance scores on wholly exterior road photographs. Compare
with the locked joint atom-role score without tuning either to the
second panel. Report no-exterior scenes separately: part similarity
alone cannot establish whether a whole view is readable exterior.
An operating threshold or corpus mask requires another independent
challenge, explicit E-loss/C-removal tradeoffs and scene-sufficiency
validation. The human-labeled exemplar panel and deterministic
selector/compiler are part of the reproducibility package; this
probe does not substitute a proprietary classifier.
