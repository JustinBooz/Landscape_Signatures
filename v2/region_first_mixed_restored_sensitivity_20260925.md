# Region-first ViT-L mixed-restored full-corpus sensitivity arm

Registered 25 September 2026 after the exact 192-photo decoder pilot,
before any full-corpus output. This is a **paired sensitivity arm** for
the broad exterior definition, not a replacement for the user-approved
historical capture/mixed/tunnel-removed arm. The pilot reproduced the
old vectors exactly and showed several degrees of displacement when
458 non-tunnel mixed atoms were restored, including on visibly valid
road and snow views (RESULTS §3m). Mixed atoms remain ambiguous: some
may carry capture apparatus, road surface or both.

Use the same 16,576,564 original rows, converged ViT-L 8×8 region
SAE code shards, decoder and high capture/tunnel part-bit maps as the
completed region-first sensitivity generation. **Keep the identical
15,903,632 eligibility vector and retained-cell bitmap.** On each
eligible row, average the 64 codes if no cell is marked; otherwise
subtract the marked-region codes from the 64-region pooled code and
renormalize by retained count. Decode from every atom except the
`capture-consistent` tier and the 293 supported tunnel atoms. This
restores only the 458 mixed atoms not tunnel-flagged relative to the
prior arm. L2-normalize to float16 1024-D. Ineligible rows remain
exact zero. No image, part, capture source or geography is newly
excluded by this arm.

Write a separate 16,576,564-row memmap and per-shard receipts, never
altering historical vectors. Bind every receipt to the specification,
code, dictionary, atom tiers/flags, exact code/pooled/part inputs and
output slice hash. Resume only when those hashes match. Before full
execution, the synthetic battery must verify bit order, sparse
subtraction, normalized decoder reconstruction, mixed restoration and
zero rows; a multi-source real pilot must reproduce the old arm under
its atom set and independently decode the new arm on intact and
marked rows. After execution, attest all original rows, eligibility,
zero rows and a spread of direct code reconstructions. Keep a
generation marker with counts and provenance.

Compare new and historical vectors on exactly matched image and
retained-part populations: displacement and restored coefficient
share by source, scene type and place block; source-balanced pole
photos and capture apparatus counterexamples. Only then decide
whether a full geometry/region/axis/clustering rerun is warranted on
this arm. A change in geometric variation is not by itself proof of
exterior meaning, and no old caption or label is transferred onto a
part-suppressed image. Paved-road suppression remains a separate
matched-row sensitivity, not the construction of this arm.
