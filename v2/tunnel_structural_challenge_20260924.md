# Post-hoc structural tunnel challenge for corrected ViT-L vectors

Designed 24 September 2026 after the broad “tunnel” caption probe was shown
to mix forest-canopy metaphor, exterior approaches and actual interiors. This
is an exploratory challenge set, not preregistered independent validation or
photographic ground truth. It does not change atom eligibility.

Use the same frozen 20,146-UID external panel, its scene weights and four
caption models. Define a structural-positive UID when at least two models
contain a measured phrase matching one of: tunnel interior, tunnel wall,
tunnel ceiling, tunnel lighting, tunnel lights, inside a/the tunnel, concrete
tunnel, underground tunnel, lit tunnel, dark tunnel. These cues nominate
engineered interiors but can still be wrong. Define a separate canopy-word
positive UID when Qwen35 has natural tunnel, green tunnel, tree-lined tunnel
or forest tunnel, and no model has a structural cue. Define a comparison UID
when no model has any whole-word tunnel term. All groups must have nonempty
captions in all four models. Keep group overlap and exclusions explicit.

Within each of Apple, Google and Mapillary sequence, compare the scene-
weighted positive-minus-comparison mean vector in the old primary and
tunnel-corrected primary ViT-L views, both unit-normalized. Report Euclidean
norms, corrected/old ratios and mean-vector directional agreement; preserve
the full reconstruction and corrected landscape-only controls. Require at
least 20 structural positives and 30 comparison images per source for a
reported structural contrast. This lower support floor is explicit because
the strict two-model set is small. No p-value or accuracy claim follows.

Inspect a deterministic, source-stratified sample of the structural-positive
images directly before using this as evidence about real interiors. Caption
agreement is not independent of common caption-model biases. If the sample
contains exterior scenes, report that and narrow the claim. This instrument
can quantify directional sensitivity under the fixed proxy; it cannot alone
certify landscape purity or a final tunnel-removal threshold.
