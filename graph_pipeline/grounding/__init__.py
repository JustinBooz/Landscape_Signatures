"""graph_pipeline.grounding — human-perception proxy concordance layer (v2 Tier 2).

THE CONSTRUCT: interim human-perception proxies validating that the embedding space
measures human landscape perception/attention (real lab/field experiments are future
work; STL-39 is the existing expert proxy, s20). Five proxy kinds:
expert classification (STL, exists) · survey perception (LABES) · institutional
designation (BLN/ISOS — `inventories.py`) · revealed behavior (photo/route density —
`photo_density.py`; locals-vs-tourists Fischer reanalysis — `locals_tourists.py`) ·
crowdsourced aesthetics (ScenicOrNot/PlacePulse transfer).

Modules here are standalone (NOT in run_pipeline.STEPS), CPU-only, read-only w.r.t.
canonical artifacts, and data-gated: they refuse loudly (naming the fetch command)
when the external proxy data has not been landed by
`scripts/one_off/fetch_grounding_data.py`. Every module has `--selftest` on synthetic
fixtures. Reporting is characterization, never pass/fail gates
(feedback: characterize, don't gate); spatial nulls are torus-shift / cell-mosaic,
never i.i.d. shuffles (the s20 / interrogation.cav convention).

`common.py` (Tier 1) owns the shared density / accessibility-residualization
primitives; `photo_density.py` prefers them when present and carries documented
fallbacks so the tiers can land in either order.
"""
