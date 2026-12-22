# Bottom-connected apparatus candidate on independent part photographs

Registered 25 September 2026 after the fixed imported-segmenter pilot,
before computing this candidate rule. The photo review shows that a
single ViT-L atom or K=128 regional context cannot separate visible
road/path from bonnets. The segmenter sometimes identifies bonnets as
`Ego Vehicle` and sometimes as `Car`; `Car` is also an exterior object,
so class identity alone is insufficient.

Use only the already saved 224×224 fixed-segmenter class maps of the
47 exact independent challenge photographs. Form 8-connected
components of pixels labeled `Car` (55), `Car Mount` (63), or
`Ego Vehicle` (64). A **candidate apparatus component** must touch
the bottom edge, span at least 40% of image width *on that edge*,
and cover at least 2% of image pixels. Do not suppress other vehicle
components. A region is nominated for suppression only if the
candidate component covers at least 50% of its 28×28 pixels;
20–50% coverage is an explicit uncertain band. These thresholds are
pilot design choices, not accuracy-optimized cutoffs. Preserve the
original segmentation map, candidate pixel component, per-cell
coverage, atom response and exact photo identity.

Measure candidate components on all 47 photographs and resulting
suppressed/uncertain cells for both atoms in the 48 cases. In
particular check the clear Google road/path examples, Apple and
Mapillary bonnets, the indoor laptop and 1404 road/path images.
Render every nominated photo with mask overlay for direct review.
The panel is selected on two atoms, so no national false-positive
rate or adoption decision follows. The imported model may misclassify
domain-shifted photographs; missing apparatus and false suppression
of a close external car are expected challenge cases. This is only
a possible high-confidence capture cue, to be tested against a fresh
source/place/seasonal panel and downstream geometry stability before
any corpus-scale filtering.
