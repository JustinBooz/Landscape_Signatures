# Region-atom context probe (2026-09-24)

The part challenge shows that individual atom roles are too polysemous for
an exterior mask: a garage-firing atom also occurs on outdoor roads, and
geographic/STL specificity would exclude a valid outdoor overpass. This
bounded probe asks whether **coactive atoms within a region**, represented
by their converged ViT-L SAE reconstruction, separate visual contexts
without labels, captions or geographic admission criteria.

Use the already frozen 128-photo multi-source reference. Hold out the
18 visually reviewed part-challenge photos by review ID, fit on the other
110 photos (7,040 cells), and assign the held-out 1,152 cells afterward.
The 75 tunnel-challenge photos are an additional external descriptive
panel. Reconstruct each region as positive sparse code × the converged
32,768×1,024 atom dictionary, normalize each nonzero vector to unit norm,
fit PCA-64 and K-means-32 on the 110-photo fit set (seed 20260924), and
freeze those transformations. Export cluster assignments, counts,
photo/source contributions and held-out E/C/U contingencies. Report
whether clusters representing both sides exist and whether any cell
context has cross-source support. Do not use held-out labels to choose K,
learn cluster names or set a corpus filter. This is a feasibility probe;
the 110-photo fit is far too small to represent the national cell
distribution and the 75 tunnel photos were caption-nominated.
