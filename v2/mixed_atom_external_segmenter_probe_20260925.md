# Imported-segmenter cross-check on the independent mixed-atom challenge

Registered 25 September 2026 after selecting and photographically
reading the 48-case independent part challenge. The locally cached
`facebook/mask2former-swin-large-mapillary-vistas-semantic` has fixed
Mapillary Vistas classes including Road, Tunnel, Ego Vehicle and Car
Mount. It is an **external corroborating measurement**, not the
dataset-derived landscape definition and not an automatic mask.

Run the pinned local snapshot on the 47 exact, hash-receipted normalized
review photographs, one photograph once. Save each 224×224 semantic
class map and an input/model/version/hash receipt, checkpointed per
image. For each of the 48 selected atom/photo cases, obtain the exact
64-cell target-atom positive response from the matching original
ViT-L code shard and calculate the response-weighted pixel fraction
of every imported class after splitting each class map into the same
8×8 cells. Also report the unweighted photo-wide class fractions.
Assert exact original-row/code identity and that per-case weighted
class fractions sum to one. Compare Road versus Ego Vehicle/Car Mount
in visually reviewed counterexamples; inspect failures as evidence of
the segmenter's transfer limits. No caption or geodata determines
either class map or verdict.

The model was trained for street scenes and its taxonomy does not
cover every interior, portrait or non-street image in this corpus.
At 224-pixel review resolution it can miss thin or ambiguous parts.
Do not treat its class IDs as ground truth, use it to label all 16.6M
frames, or threshold its output into the primary exterior mask on
the basis of this small biased challenge. This pilot asks whether a
reproducible fixed segmenter adds useful independent evidence for
road-surface and capture-apparatus sensitivities.
