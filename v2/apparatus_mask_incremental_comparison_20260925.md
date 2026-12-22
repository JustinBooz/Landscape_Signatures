# Exact-cell comparison: bottom-connected apparatus cue vs existing part bits

Registered 25 September 2026 after the source-balanced 96-photo
holdout segmenter and candidate maps completed, before interpreting
their overlap. The existing region-first arm uses high capture/tunnel
atom-role shares to nominate 8×8 cells. The new bottom-connected
vehicle component is a different, imported pixel-level cue.

Join all 96 exact original rows to their existing part-index shard.
Require original global row, source shard and 64-cell bit order to
match. Compare `old = capture_bits OR tunnel_bits` to `new = candidate
coverage >= 0.5` for every photograph and cell. Save per-photo counts
of overlap, old-only, new-only and uncertainty, and source totals.
Render every photograph with any old or new bit, showing overlap,
old-only and new-only in distinct colors, plus an unmarked original.
Read the visible content before calling either difference correct.

The old tunnel bits may rightly nominate an entire enclosed passage;
the new cue targets only apparatus. Neither cue alone defines full
exterior eligibility. A new-only apparatus cell is incremental recall
only when its pixels show apparatus; an old-only cell is not a false
positive merely because the new cue misses it. No union or cutoff is
adopted from overlap counts alone.
