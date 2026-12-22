# Residual tunnel-atom nomination after the conservative filter

Registered 24 September 2026 after the held-out corrected-vector contrast
found persistent Google tunnel separation under Molmo2 and Qwen35, and before
inspecting any atom-wise Google contrast. This is candidate discovery and
cross-source corroboration, not a second automatic exclusion rule.

Use the same frozen 20,146 external-caption UIDs and their verified pooled
ViT-L region responses. A response is the mean positive coefficient per atom
over valid regions, divided by the total positive coefficient in that frame.
Keep the exact UID-to-7B-row join, part hashes, source, and scene weights.
Do not select photographs using an atom activation or geographic metadata.

Discovery: within Google images, compare Qwen35 literal tunnel-captioned
versus other nonempty Qwen35 captions. For each of the 32,768 atoms compute
the scene-weighted difference in mean activation mass share. Rank positive
differences among atoms *not* in the registered 293 tunnel-exclusion set.
Freeze the entire ranked table, including negative and zero differences.

Validation: measure the same fixed atom-wise contrast separately in Apple
and Mapillary-sequence images with Gemma4 and Molmo2 captions. These groups
were not used to rank the residual candidates. At least 30 tunnel-positive
and 30 negative captions are required per group. Attach existing literal
tunnel-term support from the atom-caption table and the old semantic tier,
but do not use them for ranking. They may help interpret whether a candidate
was missed by the two-model same-route rule. Retain zero, missing and
opposite-sign validation values; do not select a favorable source afterward.

Report a fixed top-50 discovery list plus the full 32,768-row table. A
cross-source positive sign nominates an atom for direct photograph and region
review. It is not proof of tunnel specificity: correlated exterior roads,
lighting, winter, camera equipment and caption errors may produce the same
association. The correction may need occurrence-specific handling instead of
another global atom exclusion. No mask, embedding or fitted axis changes from
this audit.
