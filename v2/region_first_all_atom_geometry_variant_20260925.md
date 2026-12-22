# Dense geometry input for the all-atom ViT-L part-bit sensitivity

Registered 25 September 2026 while the checkpointed all-atom source
generation runs. This consumer starts only after its 2,028-shard
`complete.json` attests all 16,576,564 original rows and the inherited
15,903,632 eligibility vector. It gathers eligible rows into a
contiguous float16 1,024-D geometry variant
`vitl_regionfirst_allatom_v2`. Every output row retains its original
global index, exact image UID, manifest and geodata record, and a
cross-variant alignment row. Geodata are carried, never used to choose
eligible rows.

The vector, manifest, geodata and alignment files have per-part
checkpoint receipts, whole-file hashes, a source-generation hash and
an independent row/UID/vector audit. A missing or zero eligible vector
is an error. The variant is a **sensitivity** on old part bits, not a
certified exterior population. Only matched-row comparisons to raw,
historical atom-filtered and mixed-restored arms are justified until
the E/C/U scene and part decisions pass independent validation.

After this input is built and audited, run native full-data geometry
and co-equal clustering, then national/conditional axes as numerical
comparators. Photograph and localized-language interpretation must
trace the same retained-part generation. No old whole-image caption
or measured name is silently transferred onto a part-suppressed row.
