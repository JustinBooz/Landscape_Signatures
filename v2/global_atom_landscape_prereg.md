# Global atom landscape evidence and review

Registered 2026-09-23 before production. User requests global landscape-signal assessment
across the dictionary and authorizes using the available machine resources to do it now.
This extends the 188-atom STL-nominated pilot to all 32,768 current ViT-L region atoms.
No STL contrast, community concentration, word cue, seed flag or source threshold selects
which atoms enter. Every corpus row is accounted for; patch decode failures remain missing.

## Frozen population and computations

Use the exact identities and full 16,576,564-row metadata prepared by
`index_landscape_signal.py`, current seed-0 epoch-149 untruncated region codes, and exact
patch-decode sidecars. Retain the old scan and its outputs as a separate generation. No
new backbone fitting or caption backfill is required. The defective `seed_stable` flag
is excluded. Words remain measured rankings, never automatic validated names.

For every atom accumulate valid frame count, valid region count, sum/squared sum of frame
maxima, summed activation at each of 64 grid positions, peak-position histogram, counts
by source and STL (including unknown and lake), and exact distinct adaptive-place support
via a bitset. Zero or nonfinite region norms are excluded after applying the authoritative
decode mask. Missing frames cannot acquire support through SAE encoder biases. Metadata
uses int64 adaptive ids, with an explicit compact place-index mapping.

Select two strongest and two deterministic hash-sampled firing examples per atom per
source, each from distinct adaptive places within its sampling arm. Strength ties use
native row order; hash order uses fixed SplitMix64 of atom and native row (seed pinned in
code). Hash-sampled cases represent firing images with a place cap, not all images or an
unbiased national sample. Store atom, native row, peak, amplitude and place. All sampling
is independent of STL labels. A source with fewer available places contributes fewer
examples. Keep all atoms, including inactive or unsupported ones.

Parallel workers handle disjoint fixed 32-shard batches; each writes atomic statistics,
place bitsets, examples and an input-hashed receipt. Reduce batches in fixed order.
Integer counts, support and selected examples must be invariant to batch partitioning;
float sums allow roundoff. No image-by-image or geographic all-pairs matrix is formed.
Worker count and batch size control execution only. Heavy jobs use the common RAM gate.

## Semantic evidence and review outputs

Export a row and review entry for every atom with the measurements above, full existing
DINO.txt rankings, correctly mapped descriptive consensus and capture flags. Supply full
photograph context and localized activation for selected examples. Visual rendering uses
the production centered 518-pixel crop; retain explicit failures and canonical-tar status.
Render at least one strongest and one hash-sampled example for each supported atom, with
source diversity where available; additional selected examples remain addressable.

Expand current region-to-scene descriptive correspondence to all region atoms in bounded
blocks using the frozen 35,825-image pool and its existing spatial/strict masks. Select
up to three positive partners on spatial discovery, with >=10 firing discovery places;
evaluate fixed pairs on later splits and report unsupported atoms. This companion uses
a selected pool, not the full national population, and is not semantic proof. Existing
weights are retrospective; strict contrasts remain sensitivities of spatially selected
partners. Pin identities; never construct a full dense atom-by-atom matrix in memory.

Landscape, capture interference, appearance, mixed content and uncertainty are review
dimensions, not mutually exclusive labels inferred from STL. Word associations and
statistical diagnostics populate evidence, not a certified landscape-quality score.
The all-atom review inventory explicitly distinguishes evidence generated, photographs
available, visually assessed, and meaning validated. Never silently mark unreviewed atoms
as landscape-free. Atom meanings are established from localized examples across contexts;
rare/ambiguous atoms remain unresolved. The attention selector requires this distinction.

## Known-answer and real-input checks

Dense oracle for all-atom pooling, counts, positions and maxima; dead/rare atoms retained;
missing-input bias; high uint64 place/region bits; deterministic ties; same-place cap;
source separation; STL-label permutation cannot change examples or atom eligibility;
chunk/batch invariance and deterministic sample merging; UID/local/native alignment;
stale inputs/code/output refusal; full-row accounting. Verify overlapping production
maxima against current raw codes and the first index. Scene companion sparse/dense and
paired-correlation agreement; constant atoms unsupported and selected partners frozen.
Render checks preserve coordinate orientation and crop transformation. Numerical tests
do not certify semantics or sampling independence.
