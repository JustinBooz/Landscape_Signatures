# Zone concept profiles — the direct route (registration)

**Registered 2026-09-09 20:10** (pipeline session, caption lane). **Ruling:** user 2026-09-09 ~19:50 — *"Definitely 1. I want a
concept to emerge, not pass some arbitrary gate and I doubt concepts for a zone will be a clean single word, but more usefully a
cluster of words."* Purpose: concepts for the 53 joint zones from the photographs' own language, without going through atoms.
**Characterise, never gate:** nothing here decides whether a zone "has" a concept; every zone gets its full measured profile and
its clusters of words, with the null level printed beside each number.

## 1. Units and frames
- **Zones:** the 53 joint-K48 zones of the 7B variety field (`dimzones_assignment.parquet::zone_z_joint_k48`, the unit set every
  frame is read against — ruling 2026-09-03). Frame → zone = the zone of the nearest lattice site within 3.5 km (the s34/s38 convention).
- **Frames:** the union of the stratified caption campaign (55,971 frames, four families) and the targeted store (69,965 frames,
  molmo2; gemma4 when it lands). Term presence per (frame, family) from the two certified term caches (same extractor config).
- **Vocabulary:** terms named on ≥ 50 frames of the union (recomputed, recorded); the DINO.txt text view uses the subset present in
  the fingerprinted 11,571-term matrix (vocab sha checked, audit F17).

## 2. Statistic (certified pieces, reused verbatim)
- Per zone × family: **Fightin' Words z** (`legc_caption_concept.fw_zscores`, informative Dirichlet prior, mass 1,000) of every
  term, in-zone frames vs all other captioned frames of that family. A vectorised implementation is used for the null sweep and is
  asserted equal to the certified function to 1e-9 (battery arm).
- Across families: the **A8 weighted Stouffer consensus** (`consensus_stouffer`, the marker's weights 1.0 / 1.0 / 0.75 / 0.875, lineage-
  aware tiers T1 ≥ 3 lineages, T2 = 2). Targeted frames carry one or two families, so tiers there are structurally T2 or lower — the
  tier is printed, never used to drop a term.
- **Null:** torus shift of the zone's own site set (200 shifts, |shift| ≥ 10 km, wrapped in the lattice box, self-masked: frames of
  the true zone excluded from the shifted set), same statistic → per-term null distribution; reported as the null 95th quantile
  and the empirical p. "Above null" (Z > q95) is a soft inclusion flag for the clustering step, printed, not a gate.
- **Capture vs environment:** every term carries the s38 capture-partition class (dashboard, windshield, watermark …) so a zone whose
  profile is a camera reads as such.

## 3. Clusters of words (the deliverable)
Per zone, the top-60 terms by consensus Z: (a) **co-occurrence view** — Jaccard similarity of term presence over the zone's frames,
average-linkage agglomerative clustering, k chosen by silhouette in 2..8; (b) **semantic view** — cosine in the DINO.txt text space,
same clustering; the agreement of the two views (ARI) is reported per zone. Each cluster = its words ranked by Z, a lead word, its
cohesion (mean pairwise Jaccard), the share of its words above null, its capture share, and the number of zones in which at least
half its words are above null (shared vs zone-specific concept). One sheet per zone in `zone_concepts.md`.

## 4. Convergence with the atom route (reported)
Per zone: word overlap between its clusters and (i) the DINO.txt top-5 of its zone-specific atoms (s42), (ii) the channel-A terms of
those atoms (s39). Agreement across independent channels is the evidence that a concept emerged; disagreement is listed.

## 5. Battery (code path only) → `ZONE_CONCEPTS_CERTIFIED.marker`
(A) vectorised FW == certified FW (1e-9); (B) a term planted into one zone's captions at 8× … 1.25× rates is recovered above its null
at every rate ≥ 1.6× (the legc battery's ladder); (C) a random torus-shifted pseudo-zone yields ≤ 5 % of terms above q95.

Outputs: `graph_pipeline/outputs_v2_7b/zone_concepts/{zone_terms.parquet, zone_clusters.parquet, zone_concepts.md, meta.json}`. CPU.
