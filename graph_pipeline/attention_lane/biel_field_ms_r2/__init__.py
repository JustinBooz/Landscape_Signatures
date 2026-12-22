"""Biel observed-territory multiscale field (engineering generation 2026-10-18; Codex handoff accepted by the user, DECISIONS 2026-10-18).

A separate field-learning stage over the FIXED teacher measurement space of the campaign-2 code caches (DINO.txt-aligned image / 2 x 2 band
configuration vectors, atom presence), with the visual encoder frozen and never updated. It first measures the observed field directly
(capture-weighted empirical distributions over overlapping neighbourhoods at several scales), then fits a location -> distribution field whose
atoms are real observed configurations, and evaluates descriptive fidelity and independent-capture persistence separately; whole-district
holdouts are a separate stress test. Recipe: `v2/biel_field_multiscale_recipe_20261018.md`. Nothing here claims a result.

Isolation: this package imports `biel_field` read-only (cache reader, hashing helpers, energy-score primitives); it edits no file of
`biel_field` or of the campaign-2 drivers, so no live binding of campaign 2 changes."""
GENERATION = 'biel_field_multiscale_20261018_r2'
