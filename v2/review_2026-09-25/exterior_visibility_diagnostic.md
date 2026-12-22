# Photometric visibility is a separate mechanism, not an exterior mask

The third blind 80-photo panel exposed three night-road cases where the
previously frozen capture/tunnel atom score ranked the readable road behind
black, unreadable image cells. A deterministic post-label diagnostic measured
mean and 90th-percentile luminance, luminance spread, edge strength and two
dark-pixel fractions on each exact 28×28-pixel portion of the archived
224×224 photographs. Code and exact-image hashes are in
`scripts/one_off/probe_exterior_part_visibility.py` and
`graph_pipeline/outputs_v2_vitl_regionfirst_f3_intact_20260925/exterior_part_third_challenge/visibility_probe/complete.json`.

Mean luminance ranked visibly exterior cells above confounded/unreadable
cells with equal-photo AUC **0.840** over 22 mixed photos. For the three
night-road counterexamples g12295294, g12721670 and g9807279, the same
within-photo AUCs were **1.000, 0.914 and 1.000**. Their atom-only
nuisance ranking had previously been essentially reversed. This confirms
that unreadable darkness has an observable mechanism distinct from
apparatus/tunnel atom mass. It does **not** make brightness a semantic
exterior detector: on snowy cabin-window g8879669, luminance AUC is 0.998
because the visible mountain is bright, but the cabin boundary still needs
separate enclosure evidence. A bright dashboard or snow field likewise
cannot be distinguished on brightness alone. The measurements are
post-label diagnostics, not fitted or prospective validation of a composite.

Next generation requires at least three channels: (1) exterior-readable
content, including dark but legible places, (2) apparatus and enclosure
localization, and (3) visibility/appearance. Assign `uncertain` when their
evidence conflicts. The 8×8 cell remains an attribution unit; mixed cells
cannot be called clean simply by ranking one scalar. A frozen composite
must be checked on new exact photographs before rerunning primary geometry.
