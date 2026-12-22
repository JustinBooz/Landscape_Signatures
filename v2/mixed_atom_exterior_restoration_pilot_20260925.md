# Mixed-atom restoration pilot on exact intact photographs

Registered 25 September 2026 before scoring the fixed 192-photo
landscape-role-extremes panel. The existing ViT-L `region_first` and
tunnel-filtered primary vectors remove all atoms in the earlier
`mixed` tier globally. The 24 September exterior-scope correction
admits paved roads, buildings and infrastructure; some mixed atoms
were nominated precisely because road-corridor responses recurred
across places while also depending on image position and capture.
Their global removal may delete legitimate exterior variation. This
pilot is a **sensitivity comparison**, not a reversal of the earlier
user-approved mixed removal or a new certified primary arm.

Use the 192 exact intact photographs frozen independently in
`landscape_role_extremes/selected.parquet`. Their 8×8 capture/tunnel
bitmaps have zero high-evidence cells and all 64 regions are valid, so
the stored pooled region code describes the same whole photograph in
both arms. Decode it with the converged ViT-L region dictionary under
two atom sets: (A) the current capture/mixed/tunnel-removed set and
(B) all atoms except `capture-consistent` and the supported 293
tunnel-evidence atoms, thus restoring only eligible mixed atoms.
Preserve decoder bias and L2 normalization in both. Assert that arm A
reproduces the saved tunnel-filtered and region-first vectors to
float16 tolerance on all selected rows. Verify full global row, UID,
source shard and dictionary identities.

Report per photograph the retained mixed-atom coefficient share,
cosine and angular displacement between arms; report source-balanced
distributions and the largest changes with links to the already
frozen exact originals. Inspect whether restored signal visibly
belongs to paved roads, adjacent infrastructure, other exteriors or
capture effects; do not infer that from an atom tier or word alone.
This panel is extreme-selected on a different score, not a national
sample or an axis/geometry result. If material, the next generation
must rebuild the *whole corpus* with region-level capture/tunnel
suppression and mixed atoms restored, then compare against the old arm
on identical images and parts before adopting either as primary.
