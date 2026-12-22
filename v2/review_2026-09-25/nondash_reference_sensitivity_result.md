# Restricted-source label-free regional reference: promising, not a mask

The first eight-source, 400-photo numerical reference performed poorly
because some supposedly low-risk Mapillary reference photographs visibly
contained vehicle equipment. The preregistered sensitivity in
`v2/nondash_exterior_reference_probe_20260925.md` reused exactly the
existing 50 Apple, 50 Commons, 50 Flickr and 50 Google reference photos,
without selecting them on E/C labels. It kept all eight sources among
queries and excluded each query's own source from its exact ViT-L regional
cosine search. The decoder, query cells, photographic panels and mean
best-eight-distinct-photo score remained fixed. Code and input/product
hashes: `scripts/one_off/probe_nondash_exterior_reference.py` and
`.../label_free_exterior_reference_probe/nondash_source_sensitivity/complete.json`.

Across **100 mixed photographs** from three already reviewed panels,
equal-photo E/C AUC rose from **0.677 to 0.911**. By panel it is
**0.929 / 0.909 / 0.880**. Mapillary expansion rises from **0.415 to
0.889** (19 mixed photos) and Mapillary sequence from **0.390 to 0.891**
(16 mixed photos); no Mapillary query was discarded. This is much more
consistent with direct photo inspection than the contaminated reference.

The restriction was decided **after** inspecting reference photos and
the three panels, so the change is developmental evidence, not independent
validation. The exact-photo audit covered only five of each retained
source's 50 photos. The score still reverses in the three night-road
examples: g12295294 **0.416**, g12721670 **0.246**, g9807279 **0.406**.
Its source-specific values and lack of an operating threshold also rule
out a clean hard mask from this result alone. It can supply a separate
exterior-like part ranking channel, alongside atom roles and a visibility
channel, with uncertain outcomes where they disagree. The fourth frozen
challenge must test transfer before any promotion.
