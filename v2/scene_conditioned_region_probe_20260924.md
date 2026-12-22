# Scene-conditioned region-atom probe (2026-09-24)

An 8×8 region can contain a ceiling-like surface outdoors under a bridge
or inside a tunnel. Its coactive region atoms alone cannot always identify
whether it describes the exterior environment. This bounded probe tests
whether **DINOv3-7B scene atoms** add context to the converged ViT-L
region-atom context clusters. The 7B scene arm was computed before this
evaluation; captions and geodata are not predictors.

Use the same 128 canonical reference photos and hold out the same 18
cell-reviewed images. Read exact native global rows from the full-corpus
7B scene SAE CSR. On the other 110 photos, L2-normalize the nonzero
32,768-atom scene codes, fit TruncatedSVD-32 and K-means-8 with seed
20260924, then assign the 18 challenge and 75 independently selected
tunnel-challenge photos without changing the model. Join scene cluster
to each image's frozen ViT-L region-context cluster. Examine the
overlap of the ambiguous region cluster 31 with E/C part judgments and
the separate image-level tunnel challenge. No labels are used for
fitting, K selection or threshold tuning. The fit is too small for a
national scene dictionary; this is a feasibility check, not a mask.
