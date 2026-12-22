# Caption-blind tunnel-mass photographic challenge, 24 September 2026

The 75-image structural-cue review is selected by captions and therefore
cannot measure the specificity of the 293-atom mass score on ordinary images.
Use the already frozen 20,146-UID external panel only as a source-stratified
sampling frame; the selector reads **no caption terms**. Select by the saved
293-atom positive pooled-code mass share, source, image UID hash and LV95 1-km
cell. The three eligible sources are Apple, Google and Mapillary sequence.

Fixed bins: [0, 0.01), [0.01, 0.03), [0.03, 0.08), [0.08, 0.16), and
[0.16, 1]. Require five distinct 1-km cells per source × bin, picking the
lexicographically smallest SHA-256 of `tunnel-mass-blind-v1|image_uid` in each
cell's first occurrence. This yields 75 photographs. Before inspection, pin
UID/global-index, bin and image manifest identity; verify each canonical
archive member against its cache bytes, render source/bin sheets without
caption terms or score printed on the images, and retain source-shard hashes.

Inspect every image for the visible camera context: enclosed engineered
tunnel or open-sided gallery, exterior portal approach, exterior landscape or
street, natural cave/rock shelter, or uncertain. Visible tunnel content and
visible landscape can coexist; a photograph category is a diagnostic, not
automatic atom or image exclusion. The bin-stratified panel is not a
population-prevalence sample; its frame is caption-complete, not the full
corpus. Report per-bin examples, misses and natural/capture counterexamples
and source differences, without optimizing a threshold on the same sample.
