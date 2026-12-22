# Tunnel-atom exclusion amendment, 24 September 2026

User ruling: “We need to filter tunnel atoms, they should not be landscape-consistent.”
The earlier geographic-evidence tier is insufficient: engineered road tunnels can
replicate across places and capture sources. The 293 atoms with literal tunnel
phrases supported by both Gemma4 and Molmo2 on the same capture route form a
conservative, reproducible **tunnel-evidence exclusion set**. They may not be
counted as landscape-consistent. In the corrected primary ViT-L reconstruction,
remove them in addition to the previously removed mixed/capture tiers. In the
landscape-only control, retain landscape-tier atoms only if not tunnel-flagged.
The unfiltered reconstruction remains the control. No source/STL/geography
metadata are used to set the flag. The 293 include 138 previously L-tier atoms;
this does not rewrite their historical measured evidence, but supersedes their
eligibility for the corrected landscape arm. The 16 previously capture-tier
and 44 mixed-tier tunnel atoms were already excluded from the primary arm;
this amendment newly removes 233 from it.

Produce new 16,576,564-row, 1024-dimensional normalized ViT-L memmaps by
streaming the 2,028 verified pooled-response parts and the original decoder.
Use identical row order, explicit zero rows and a new generation; do not edit
the earlier memmaps or geometry in place. Per-part receipts must pin source
hash, atom flags, decoder, code and spec, and verify output block hashes on
resume. Attest full unique row coverage, zero rows, and sampled exact
reconstruction before F3 may consume the new primary and landscape-only
vectors. The F3 fit must be reprepared on these new inputs. Earlier partial
F3 axes and the ongoing geometry are historical controls, not corrected fits.

This is a conservative lower-bound filter: top-10 caption terms can miss other
tunnel atoms; flagged atoms can also activate on natural caves or other
landscape content. Report that tradeoff and test any further exclusions on
independent photographs. Do not label an image as non-landscape merely because
a flagged atom fires.
