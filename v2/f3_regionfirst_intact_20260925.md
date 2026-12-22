# F3 on common zero-evidence whole photographs

Registered 2026-09-25. The region-first ViT-L sensitivity arm has
part-suppressed vectors for mixed images, but AIM and V-JEPA retain
whole-scene vectors. A cross-backbone fit must not pretend these are
matched views of the same content. Use the existing exact-UID aligned
one-million-photo F3 preparation and retain only frames with all 64
valid ViT-L regions and **zero** high capture and tunnel part-map bits,
in addition to its original finite/nonzero eligibility. On such frames,
the region-first ViT-L vector is byte-identical to the previous
tunnel/capture-atom-filtered whole-scene vector, and all three families
see the same entire photograph. Freeze the source counts, original rows,
eligibility vector, upstream hashes and array links in a new generation.
The small generation lives on the repository filesystem because the
large prior view arrays are linked rather than copied and EXTERNAL_3
does not support symlinks.

Zero high-evidence bits are **not an exterior certificate**: independent
photos include missed interiors, camera foreground and glare. This is
a cross-backbone **sensitivity frame**, compared to the original F3 and
the new region-first ViT-L PCA, not a definitive landscape axis set.
Photographic pole review, source/place transfer and retained-content
validation gate names. Mixed-image ViT-L part vectors may subsequently
be projected into the fitted DINO frame, but AIM/V-JEPA whole-scene
scores on those mixed images are not called part-level validation.
