# ViT-L all-atom region-first full-corpus sensitivity

Registered 25 September 2026 after the independent 96-photo
joint-score challenge and manual exterior-part decoder pilot. The
global `capture-consistent` atom tier fires on unmistakable paved
exterior roads; excluding it globally removes 11–14% of code mass
from three clear road photographs. This arm tests the numerical
consequence of **retaining all 32,768 converged region atoms** while
using the already completed region-first capture/tunnel part bits.
Those old bits also make documented mistakes. This is a sensitivity
generation, **not** a certified clean-exterior mask or replacement
for an eventual tri-state E/C/U part ledger.

Use the same 16,576,564 original rows, exact 2,028 ViT-L region-code
shards, decoder, 8×8 part index and eligibility vector as the
completed region-first arm. Preserve its **15,903,632 eligible rows**
and exact retained-cell counts. For eligible intact rows, decode the
mean of all 64 region codes using all atoms. For eligible marked rows,
subtract marked codes from the pooled 64-region code, divide by the
retained count, decode using all atoms, L2-normalize and store float16.
All ineligible rows remain exact zero. Do not use captions, geodata,
source or spatial position to alter eligibility. A paved road is not
removed simply because its region atoms were historically associated
with capture source.

Freeze a contract hashing the specification, code, decoder, old
eligibility receipt and input inventory. Each shard receipt records
exact code, pooled-response, global-index and part-index hashes plus
its output slice hash; resume only on exact agreement. A synthetic
battery checks bit order, sparse subtraction, all-atom decoder and
zero rows. A three-source real pilot checks direct region-code means
for intact and marked rows and compares full-code reconstruction with
the stored raw ViT-L vector. After completion, verify all rows and
eligibility, then compare matched-row geometry against raw and the
historical atom-filtered/458-mixed-restored arms. Any differences are
numerical sensitivity, not automatic evidence of cleaner landscape.

The primary future generation must instead select genuinely exterior
parts with explicit uncertainty and keep all atom responses **inside
accepted E parts**. Existing full-image-context region codes are an
ablation substrate: suppressing a part does not re-encode its
neighbors, and this limit must be measured before claiming literal
clean-scene embeddings. Road deletion is a separate paired control.
