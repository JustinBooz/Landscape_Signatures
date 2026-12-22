# Comparing refitted F3-L frames

Producer `scripts/one_off/compare_f3_landscape_frames.py` consumes completed,
hashed full-reconstruction, capture/mixed-removed and landscape-tier-only fits and
their common caption-panel scores. No production run until all receipts exist.

Compare regional DINO coordinate spans at diagnostic ranks 16/32/64/128 where
available, retaining numerical rank and every principal-angle cosine. The three
DINO reconstructions share decoder coordinates; no cross-family basis dot product
is used. SVD handles rank deficiency. This grid does not redefine admitted axis counts.

Independently, on common observed images, find a one-to-one absolute weighted-score
correlation assignment between each filtered fit and the full control on saved
caption folds 0/1. Freeze the assignment and sign; report paired correlations on
folds 2/3. These folds can overlap original axis discovery, so the result is
retrospective and not independent semantic validation. Axis matching is descriptive,
not causal correspondence; degenerate spans may be stable despite unstable columns.

Signed-permutation recovery, rotation-invariant span identity and rank-deficiency
checks pass; receipt `review_2026-09-24/f3_landscape_frame_checks.json`. Report
stability alongside caption and photographic counterevidence, not as proof of purity.
