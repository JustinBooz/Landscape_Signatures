# Fourth blind challenge: part ranking transfers, hard mask remains open

The fresh fourth panel was frozen from 80 exact archived photographs in
80 distinct ViT-L code shards, ten per source and disjoint from the third
panel. One score-blind reader assigned 3,821 E, 1,201 C and 98 U cells;
27 photographs have both E and C. The selection, rendered originals,
labels and exact hashes were completed before opening any fourth-panel
scores. See `exterior_part_fourth_challenge_20260925.md`,
`scripts/one_off/compile_exterior_part_fourth_labels.py`, and receipts
under `.../exterior_part_fourth_challenge/`.

The previously fixed 200-photo, four-source cross-source ViT-L regional
reference ranks E above C with equal-photo mean AUC **0.929** across the
27 mixed images (photo bootstrap 95% interval **0.899–0.956**). Its
contaminated 400-photo, eight-source parent reaches **0.747** (interval
**0.665–0.825**); paired mean gain **0.182** (interval **0.108–0.265**),
with improvement in 21 images, worsening in two and four ties. No
four-source photo has an E/C AUC below 0.5. Mapillary expansion and
sequence query photos remain in the test; their respective mean AUCs
are **0.972** (three mixed photos) and **0.953** (five). This is
independent-panel support for a useful exterior-like **ranking** channel,
not for a universal score cutoff or source-restricted query population.

The two full-corpus ViT-L atom-role channels also rank well on this
panel: landscape-consistent mass E AUC **0.941** (interval
**0.919–0.962**) and capture-plus-tunnel mass C AUC **0.966**
(interval **0.946–0.983**). Both are measured on all atom responses
in the exact 8×8 cells; no word or caption labels decide their scores.
The reference and atom channels are correlated observations of ViT-L,
not independent confirmations by separate backbones.

**Decision:** a useful within-image part ranking has now transferred to
another frozen all-source panel. A clean primary exterior mask is **not
yet certified**: this cohort has one visual reader, deliberately
score-stratified composition, no frozen operating threshold, and fewer
night/visibility failures than the third panel. The third panel's
night-road reversals remain counterexamples. A production rule must
retain U for conflicting or mixed 8×8 cells, preserve roads and other
outdoor built content, and demonstrate an acceptable exterior-loss versus
nuisance-removal tradeoff on independent photographs. The raw and old-bit
all-atom full-corpus reconstructions are comparators, not this clean
generation. Evaluation receipt:
`.../exterior_part_fourth_challenge/frozen_score_evaluation/complete.json`.
