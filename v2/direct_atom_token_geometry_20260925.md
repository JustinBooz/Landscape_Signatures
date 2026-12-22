# Direct masked atom-token geometry (25 September 2026)

The unit is each observed 8×8 region's sparse 32,768-atom activation code
and its original (row, column). The E mask selects tokens; every atom in a
retained token remains eligible. A pooled mean may generate candidate image
neighbors but cannot define the accepted graph, clusters, regions or axes.
Hard 2×2 bins and variance summaries are interpretation/QC only.

For tokens at grid positions c and d, use a nonnegative atom similarity
(cosine of L2-normalized nonnegative sparse activations) times a smooth
Gaussian positional kernel on the 8×8 grid. The image kernel is the sum
over observed token pairs, divided by the geometric mean of each image's
own observed-token kernel energy. This handles intact and partial images
with the same rule; masked cells contribute neither signal nor denominator.
Report effective positional overlap separately from content similarity.
Low retained count or overlap increases uncertainty and may make a pair
ineligible for a high-confidence graph edge.

Use a deterministic sparse random projection only as an acceleration of
atom cosine for candidate shortlisting, with a frozen seed and width. The
64-dimensional sketch is too noisy for final edge ordering on the first
within-source test (mean top-ten agreement 0.535 across 20 queries), but
its top 50 contain 0.925 of the exact top ten within the 100 sketch
candidates on the same test. Therefore exact-score the top-50 shortlist
from original sparse codes; the sketch graph is provisional. This recall
estimate is restricted to the first Google shard and needs source-spanning
review before acceptance. The 8×8 positional kernel is retained exactly;
no hard spatial bin enters the geometry.
Preserve original UID/row, code-shard and cell address, E bitmap, source
hashes, sketch seed/matrix, per-image norm and support in receipts.

Fit token axes or factors across retained region tokens. Then describe each
image by the distribution of those token scores over its observed locations,
their variability and atom co-occurrence. Image-level named axes require
photographic and caption evidence and clear distinction between geography,
capture and appearance. Downstream graph/region/axis outputs must identify
the direct-token metric generation.
