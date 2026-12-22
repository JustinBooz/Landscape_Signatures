# Fresh full-corpus tunnel-evidence candidate audit

Registered 2026-09-24 after completion of the exact 8×8 part index,
before looking at any newly selected photographs. This is a **new**
source-balanced photographic challenge, disjoint by global row from
the 4,096-photo region-context fit, 128-photo visual reference and
75-photo structural tunnel panel.

From each of eight capture sources, deterministically sample six
photographs with at least eight tunnel-marked 8×8 cells and four with
zero tunnel-marked cells, using the smallest seeded 64-bit hash of
global row within each source/stratum. Require all 80 valid photos to
have exact original-row metadata and extract from the canonical tar
resolver with image-byte SHA-256 receipts. Render source-specific
contact sheets with the whole square-cropped photograph and its
8×8 tunnel-evidence overlay. Label the image-level exterior, mixed,
interior or uncertain state directly from the photograph. For mixed
images, inspect whether visible exterior cells would be lost by a
whole-image exclusion. Do not consult captions, geodata or the source
to decide visual content; source is only a balancing stratum.

This selected 80-photo audit estimates neither national prevalence nor
probability calibration. It can reveal obvious false positives and
source failures of the **candidate queue**. It cannot certify zero
markers as an exterior photograph or validate an 8×8 semantic mask;
those need a larger independent part-level review. Until then, the
queue may trigger review or conditional part handling, not irreversible
whole-image exclusion.
