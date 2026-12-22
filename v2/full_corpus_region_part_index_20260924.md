# Full-corpus candidate region-part index

Registered 2026-09-24 after the 86-cell source-balanced context audit.
The input is the completed, exact-row 8×8 continuous ViT-L region-role
map. The 128-photo visual reference and 75-photo tunnel challenge
precede this computation. The K-means region contexts are excluded from
automatic suppression because the photographic audit showed exterior /
interior polysemy in each selected context.

For every valid image, persist two 64-bit little-endian 8×8 region maps:
capture-consistent code-mass share at least 0.25 and tunnel-associated
share at least 0.20. These thresholds were declared for the earlier
part challenge; the output is an **evidence index**, not a semantic
mask. Preserve exact global row, source, valid-region count, bit counts
and top/bottom-half counts. All invalid-input images receive zero bits
and an explicit invalid flag, never an inferred all-exterior status.

Checkpoint by original code shard. Each shard receipt binds its input
size and modification time, this specification and code hash, output
hash, row count, valid count and flag counts. Revalidate receipts on
resume. A battery checks bit order, threshold boundaries, invalid
handling and part-count identities. Reconcile 2,028 shards, 16,576,564
rows, 16,496,270 valid images and 1,055,761,280 valid regions against
the completed parent. An independent direct-role oracle already checked
the continuous parent; this index must be a deterministic thresholded
consumer of that parent.

`capture_bits` and `tunnel_bits` point to **review candidates**. A zero
bitset means no *known high-mass* capture/tunnel evidence, not that the
entire image is exterior. Widespread tunnel evidence may flag a whole
tunnel; localized capture evidence may nominate parts of a mixed
image; both require visual validation before a production eligibility
route or downstream geometry is certified. Built exterior content is
always admissible. No captions or metadata determine cell eligibility.
