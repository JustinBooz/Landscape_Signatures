# Known classes plus novel-class discovery — STL-supervised probe and what it does not explain (registration)

**Registered 2026-09-12 11:49** (pipeline session; user 2026-09-12: "Let's queue the known classes plus novel-class discovery work").
Question: how much of the Swiss landscape typology (STL, 38 types with ≥ 30 cells) is visible in the photographs, and what visual
structure exists that STL does not name: subtypes inside a type, types the photographs merge, regional variants of a type, and
coherent places whose look does not match their type.

## 1. Probe (s51, GPU)
- **Frames:** the s44 F3 frame draw (2,184,877 frames, ≤ 120 per 1-km cell, the same balanced draw the regions were built on) with an
  STL label (`stl_point_validation.parquet::TYP_NR` ≥ 0); types with ≥ 30 labelled cells.
- **Inputs:** the 7B frame embedding (4,096-d), capture residualised before the probe (within-cell OLS on the registered capture design,
  as s46). Comparison inputs: ViT-L (1,024-d) for the DINO pair.
- **Hold-out:** 20 % of 5-km blocks held out entirely; training frames that share a capture sequence with a held-out block are dropped
  (place AND drive unseen). Five folds by block. Baselines: majority type; coordinates-only kNN (k = 15) on the same folds.
- **Models:** multinomial linear probe (the reported model) and a one-hidden-layer MLP (512 units) as the ceiling; AdamW, 4 epochs.
- **Reported:** accuracy, balanced accuracy, top-3, per type recall and precision, the confusion matrix, per-block recall (identifiability
  map), the linear probe's per-type direction. "Perfect" is not a target: the held-out score IS the measurement.

## 2. Discovery (s52, CPU; every claim through the s44 tests — sharper than a smooth field, split-half by capture drive, cross-backbone,
   capture badge — and the Amendment-2 persistence rule)
- (a) **Subtypes:** for each type with ≥ 300 cells, the s44 regionaliser on the FD cell field restricted to the type's cells (contiguity
  inside the type), ladder K 2 … 12; persistent regions inside a type = subtypes; the non-contiguous counterpart by the place-type route.
- (b) **Merges:** type pairs whose symmetrised held-out confusion exceeds 0.25 of the smaller type's recall, reported with their
  boundary contrast from the STL line test (a merge is a pair the photographs do not separate AND whose line is not visible).
- (c) **Regional variants:** per type, held-out recall inside each FD lineage vs the type's overall recall (binomial, BH q ≤ 0.05);
  a type recognised in some lineages and confused in others has regional variants, listed with the confusing type.
- (d) **Novel patterns:** cells whose held-out majority prediction disagrees with their label; connected components of such cells
  (queen contiguity, ≥ 20 cells) that share one (label, prediction) pair = coherent failure regions; each passes or fails the s44
  tests on the FD field; passing ones are candidate patterns STL does not name and receive a region profile (s47 machinery).
- (e) **Type vocabulary:** each type's probe direction read against the 35 shared axes (cosine with the 7B loadings) and the atoms
  enriched in the type's frames (cell incidence vs a torus null, as the profiles), both in verbatim terms — annotations, never names.

## 3. Battery (code path) → `STL_DISCOVERY_CERTIFIED.marker`
(A) a planted subtype inside one type's cells (offset 1.5 sd on three FD axes, contiguous blob) is recovered at Jaccard ≥ 0.5 and admitted;
(B) a smooth field inside a type yields ≤ 10 % admitted subtypes; (C) a planted failure region (labels flipped to a neighbouring type on
a contiguous blob) is recovered as one coherent failure region.

Outputs `graph_pipeline/outputs_v2_7b/stl_discovery/{probe/, subtypes/, merges.parquet, variants.parquet, novel/, vocabulary/, report.md}`.
