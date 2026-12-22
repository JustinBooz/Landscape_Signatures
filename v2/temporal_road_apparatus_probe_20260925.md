# Temporal photographic check on road false exclusions

Registered 25 September 2026 before opening neighboring original photographs.
This is an exploratory error analysis, not a trained mask or a source-wide
certificate. Test the two clear exterior Mapillary road counterexamples in the
independent 96-photo holdout: global rows 9767227 (sequence, `img2`, native)
and 4976544 (pano CH, `img1`, fov90, `_0_180` orientation). Select archived
neighbors from the *same capture source, image type, FOV variant and panorama
orientation*, within 100 m and 120 s of the target; use the exact frames at
−7.228, −5.136, +5.173 s for the sequence and −4, −2, +2, +12 s for pano CH.
Selection is frozen by these offsets and provenance before visual reading.
The capture metadata finds candidate frames only. Read the actual archived
pixels and exact-image hashes to decide whether a region depicts exterior
pavement, camera apparatus, or an ambiguous overlap. Do not infer visual
content from proximity or time alone. Compare persistent image coordinates
with scene motion, but note that a forward-facing road can remain at similar
screen positions as the camera moves. This probe may explain existing errors;
it cannot define a universal temporal rule or fix single-image sources.
