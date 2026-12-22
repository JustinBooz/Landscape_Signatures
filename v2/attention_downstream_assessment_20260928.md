# Downstream instrument on the verified gallery: internal assessment (2026-09-28/29; run `attention-downstream-gallery`, relaunched 22:00 after a provider-transfer NaN fix, complete 2026-09-29 00:57)

Inputs, registration and contract: `attention_downstream_field_audit_20260928.md`, `attention_downstream_registration_20260928.md`
(+ Amendment 1), `attention_training_data_contract_20260928.md`. Outputs and receipts:
`graph_pipeline/outputs_v2_vitl/attention_lane/scene_graph_campaign/downstream/gallery_U4E8_20260928/` (`audit.json`,
`features/`, `controls/`, `aggregate/`, `representation.json`, `empirical.json`, `report/index.html`, one receipt per stage).
Code `graph_pipeline/attention_lane/downstream/` (version `sg_downstream_v1_20260928`); battery `downstream_battery.json` 22/22.

**Population (every number below is conditional on it).** 106 photographs = the eligible third of a 320-image directional
gallery (q5 / q95 poles of sixteen displayed directions); 214 excluded by the unchanged rule (210 with more than four
uncertain cells, 4 outside the domain). Not a representative national sample. One image per capture badge and (with one
exception) per adaptive place: no repeated captures.

## 1. Statuses

| status | result |
|---|---|
| feature construction | complete: 424 layer rows (106 images × 4 layers), spatial 72 / relations 57 / attention 36 columns, composition 106 × 32,768 sparse (85,006 non-zeros, 11,667 atoms), part composition 3,392 × 32,768; NaN shares 0.6 / 1.0 / 0.15 % (explained unknowns) |
| engineering | **passed**: node renumbering changes no feature (max abs 0.0, three seeds); row reordering 3 × 10⁻¹⁶; composition exactly preserved under content–geometry reassignment; relation denominators and attention marginals preserved under their reassignments; synthetic planted signal recovered, synthetic null shows no positive gain; battery 22/22 on the current code |
| empirical | complete on 13 supported outcomes (8 camera-location covariates independent of the imagery; 4 axis directions and the gallery pole as reconstruction targets); unsupported: biogeographic region (classes of 4–6 images), three LABES element shares (14 images in municipalities with ≥ 5 respondents). Reading: **composition carries information; spatial, relations and attention add none that survives the registered rule** (§4) |
| human validation | **not_run** (no judgments exist; importer and contract in place) |
| readiness for expanded extraction or training | **not granted by this run**; see §7 |

## 2. What the instrument demonstrates (engineering and representation, gallery)

**Composition is conserved and layer-invariant.** Summing a part's area-weighted activations over the eight parts gives the
same per-image atom value at every layer (max abs difference 5.6 × 10⁻¹⁷): the eight per-part values are additive shares of
one image-level quantity, so composition is built from sums (or cells), never from node averages.

**Arrangement is represented beyond content.** With composition held exactly fixed and another image's arrangement
substituted (parts matched by area rank), the spatial family moves by more than the median inter-image distance for
67–72 % of images (three seeds, layers 12 and 18). Two images can share composition and differ in configuration, and the
instrument sees it.

**Content is associated with position inside images (leakage-free).** A part's role shares are predicted from its geometry
plus the *other* parts' composition with held-out R² 0.59 (landscape) / 0.70 (mixed) / 0.31 (capture) / 0.42 (weak) at layer 12,
against 0.24 / 0.09 / 0.10 / 0.34 from the other parts' composition alone and 0.50 / 0.69 / 0.27 / 0.27 from geometry alone
(68 ten-km groups; layer 18 within 0.02). Where a part sits, how large and how far it is tells more about what it holds than
the rest of the image does.

**Qualified depth order is predictable from content.** Among 1,230 determined pairs (layer 12; majority class 0.59), image
position alone (including the lower-part-nearer rule) reaches 0.84 accuracy, content alone 0.91, both 0.90; layer 18: 0.83 /
0.92 / 0.91. The lower-in-image part is nearer in 85 % of determined pairs.

**Eight parts retain the coarse depth layout but lose its detail.** The eight-part band shares reproduce the cell-level
(33 × 33) near / far / unknown shares with R² 0.94 / 0.76 / 0.94 directly and 0.97 / 0.84 / 0.97 through a held-out ridge;
the 30-m transition band only 0.04 directly / 0.51 held out. The share of cell log-depth variance explained by the eight parts
is 0.35 (L6), 0.63 (L12), 0.67 (L18), 0.71 (L24) at the median, against 0.57 for a content-free 2 × 4 grid and 0.73 for a
4 × 2 grid: at layers 12–18 the parts explain about as much depth structure as a fixed horizontal-band grid, and at layer 6
much less. The parts are cut on visual affinity, not on depth; depth layout inside a part is lost.

**Retrieval.** Nearest neighbours under composition agree with each other on camera-location covariates at 0.73 of the
random-pair difference and on cell-level depth structure at 0.54; spatial-only neighbours 0.92 / 0.37; both 0.75 / 0.41.
Composition neighbours carry more of the geographic covariates, spatial neighbours more of the depth structure; combining
them trades one for the other. Direction / pole agreement is at chance for every distance (0.57–0.59 vs 0.55). Counterexample
inspected: images 7793621 and 8398555 are nearest in composition (meadow, fruit trees, farm buildings, sky) and farthest in
depth structure (the first entirely near, an orchard foreground; the second with distant hills and open sky); confirming
pair 4198124 / 5892833: two close-up conifer views, both entirely near.

**Compression.** Composition SVD retains 0.28 / 0.41 / 0.58 / 0.82 of the log-activation variance at ranks 8 / 16 / 32 / 64;
the spatial family's PCA 0.69 / 0.85 / 0.97 at 8 / 16 / 32. Recovery of the cell-level bands from rank-k spatial PCA saturates
at rank 16 (near 0.94, far 0.81, unknown 0.95).

**Cross-layer redundancy.** Median between-layer correlation of a feature: spatial 0.95, relations 0.79, attention 0.57. The
four layers are far from independent observations; attention differs most across depth.

**Cross-capture consistency: unsupported.** No two gallery images share a pano base or a capture badge; one place holds
two images. The test needs images of one place from independent captures.

## 3. Aggregation and eligibility (adapter demonstrated; coverage not claimed)

Units and status (minimum three independent captures for `observed`): adaptive place 319 units, 214 `excluded_only`
(candidates, no eligible image), 105 `insufficient` (one image each); 5-km blocks 89 (4 observed); 10-km 72 (8); 25-km 47
(13); municipalities 88 (4); STL types 29 (13). Median images and captures per unit 1 (2 at 25 km and per STL type), one
provider per unit. The adapter writes image-weighted, capture-balanced and area-oriented estimands with within-unit sd, min,
max and support columns; nothing is written for empty or excluded-only units. Eligibility by provider (denominator 320):
Apple 31 / 33, Commons 2 / 2, Mapillary pano CH 41 / 78, Mapillary sequence 6 / 13, Mapillary pano 2 / 3, Flickr 3 / 6, Google
10 / 73, Mapillary expansion 11 / 112: the rule keeps Apple and the Swiss pano set and removes most Google and Mapillary
expansion candidates (uncertain cells). This is a consequence of the rule on this gallery, not a corpus exclusion rate.

## 4. Empirical evaluation (gallery; 10-km blocks = 72 groups, 5 folds × 3 seeds, group bootstrap 500; `empirical.json`)

**Outcomes.** Supported: elevation, slope, log building density 250 m, log road density 250 m, log nearest building /
forest / water / settlement distance (camera-location covariates, independent of the imagery); reconstruction targets:
directions d1–d4 (same atoms) and the gallery pole (selection variable). Unsupported and not fitted: biogeographic region
(classes of 4, 6, 6 images), LABES element shares (14 images in municipalities with ≥ 5 respondents; rule ≥ 30). Human
judgments: `not_run`.

**Ladder, out-of-fold R² (mean of three seeds, layer 12; layer 18 in brackets where it differs by > 0.02).**

| outcome | M0 controls | +composition | +axes | +spatial | +relations | +attention | availability-only |
|---|---|---|---|---|---|---|---|
| elevation | 0.05 | 0.33 | 0.53 | 0.52 | 0.54 | 0.53 | 0.05 |
| slope | −0.07 | 0.04 | 0.00 | 0.03 | 0.05 | 0.07 | −0.05 |
| log building density 250 m | 0.01 | 0.41 | 0.37 | 0.36 [0.40] | 0.38 [0.45] | 0.41 [0.46] | −0.02 |
| log road density 250 m | −0.06 | 0.31 | 0.31 | 0.35 | 0.39 | 0.40 | −0.06 |
| log nearest building distance | −0.07 | 0.20 | 0.25 | 0.31 [0.26] | 0.30 [0.28] | 0.34 [0.28] | −0.04 |
| log nearest forest distance | −0.04 | 0.36 | 0.30 | 0.34 | 0.36 [0.39] | 0.36 [0.39] | 0.03 |
| log nearest water distance | −0.03 | −0.01 | 0.01 | 0.00 | −0.01 | 0.00 | −0.03 |
| log nearest settlement distance | 0.03 | 0.10 | 0.11 | 0.07 | 0.06 | 0.07 | −0.02 |

**Paired increments under the registered rule (ΔR² with the three seeds' 95 % intervals; status only when every seed's
interval excludes 0 with one sign, the 5-km and 25-km groupings agree in sign, and the increment exceeds the content–geometry
and rotation nulls).**

- *Composition over controls*: **empirically useful (gallery)** for elevation +0.28 [0.10, 0.47 / 0.09, 0.47 / 0.05, 0.51],
  building density +0.40 [0.21, 0.47 / 0.36, 0.60 / 0.22, 0.52], road density +0.37 [0.17, 0.48 / 0.31, 0.59 / 0.17, 0.50],
  nearest building distance +0.27 [0.08, 0.46 / 0.13, 0.45 / 0.06, 0.40], nearest forest distance +0.40 [0.20, 0.61 / 0.24, 0.58 /
  0.11, 0.51]; the same five are significant under 5-km blocks and adaptive places, and six under 25-km blocks (settlement
  distance +0.14 joins). Inconclusive: slope +0.11, water +0.01, settlement +0.07. Rotation nulls for this increment lie in
  [−0.05, 0.06].
- *Axes over composition*: inconclusive everywhere (elevation +0.20 with one seed's interval reaching −0.006; building density
  −0.04; forest −0.06).
- *Spatial over axes*: inconclusive for every outcome at both layers; increments −0.05…+0.05 with intervals spanning 0; the
  content–geometry null band for this family is [−0.10, 0.03] (L12) / [−0.11, 0.08] (L18) across 24 outcome × seed draws,
  wider than the real increments.
- *Relations over spatial*: inconclusive everywhere; the largest, forest distance at L18 +0.07 [0.04, 0.20 / 0.00, 0.09 /
  −0.01, 0.14], fails in the third seed; building density L18 +0.05 [−0.00, 0.10 / 0.00, 0.10 / 0.01, 0.10] fails in the first.
- *Attention over relations*: inconclusive everywhere except nearest building distance at L12, +0.04 [0.00, 0.06 / 0.02, 0.08 /
  0.01, 0.07], above its nulls (content–geometry −0.04, −0.04, −0.02; rotation 0.00) and sign-consistent across groupings, but
  +0.00 at L18. One consistent cell among 48 family × outcome × layer readings is within what chance produces at this
  size; it is recorded as an isolated positive, not a finding.
- *Drop-one from the full model*: removing composition costs 0.00–0.03 (the axes carry the same atoms); removing the axes costs
  0.02–0.33 (elevation); removing spatial, relations or attention changes R² by at most 0.04 in either direction.
- *Layer combination*: never better than the best single layer (elevation 0.48 vs 0.53; road density 0.44 vs 0.40 is the only
  gain, within the null band).
- *Availability-only baseline*: −0.07…+0.05, indistinguishable from controls: no gain is driven by what was measurable.
- *Reconstruction targets*: composition reconstructs d1–d4 with ΔR² +0.44 / +0.32 / +0.21 / +0.27 (R² 0.61–0.68, expected: same
  atoms); spatial, relations and attention add nothing beyond it (attention on d1 at L18 +0.09 in two of three seeds). The
  gallery pole is at chance for every model (balanced accuracy 0.50–0.56): each image's pole belongs to a different direction,
  so the label is not one construct.

**Provider transfer (train on all other sources, test on the held-out source, layer 12, R² on the held-out source).**
Google (10 images): elevation 0.58 → 0.80 → 0.82–0.84 along the ladder, road density 0.59 → 0.76 → 0.85–0.87, building density
0.68 → 0.63 → 0.71–0.72. Mapillary pano CH (41): composition alone 0.48 (elevation), 0.54 (building density), 0.37 (building
distance), 0.28 (forest); **adding the axes lowers these to 0.23 / 0.12 / 0.09** (forest rises to 0.40), and spatial / relations /
attention recover part of the loss (0.24–0.32) without reaching composition alone. Apple (31): negative or near zero for every
model except axes on elevation (0.27) and building density (0.17); Mapillary expansion (11): negative or ≤ 0.28. Commons,
Flickr, Mapillary pano and Mapillary sequence: unsupported (< 10 test images). Reading: what transfers across providers is the
composition; the axes and the configuration families fitted on the other providers do not transfer to the Swiss pano set or
to Apple.

**Negative controls (evaluation machinery).** Grouped outcome rotation gives increments within ±0.06 for composition and ±0.03
for the other families; content–geometry reassignment gives the null bands quoted above; relation and attention reassignments
leave counts and marginals unchanged (§1) and their evaluation increments inside the same bands.

**Cost.** Empirical stage 11,342 s on four CPU threads (3.2 h; the ladder ≈ 1.9 h, groupings ≈ 0.9 h, controls ≈ 0.6 h), peak
RSS 4.7 GB, downstream outputs 23.8 MB; features 5 s, engineering 101 s, representation 9 s.

## 5. What adds demonstrated information / what is inconclusive / what remains untested

**Demonstrated (engineering).** The instrument distinguishes composition from configuration: same composition, other
arrangement moves the spatial family by an inter-image distance (67–72 % of images); node renumbering and row order change
nothing; denominators and marginals survive their reassignments; a planted arrangement signal is recovered and a composition-only
synthetic yields no positive gain. Content is associated with position inside images (role shares from geometry + other-part
composition R² 0.59 vs 0.24) and qualified depth order is predictable from content (0.91 vs 0.84 from position). Eight parts
retain the near / far / unknown layout (R² ≥ 0.84 held out) but not the 30-m transition band or within-part depth gradients,
and explain no more cell-depth variance than a fixed horizontal-band grid at layers 12–18.

**Demonstrated (empirical, gallery, camera-location covariates).** Atom composition carries reproducible information about
the camera's surroundings: elevation, building and road density, distance to buildings and forest, with increments of 0.27–0.40
in held-out R² at 5-km, 10-km, 25-km and place groupings, above all nulls, and it is the only family that transfers to the
held-out Swiss pano and Google sets. This is information about the **camera location**, not the visible scene.

**Inconclusive.** Every spatial, relation and attention increment on every supported outcome at both primary layers, except one
isolated attention cell (nearest building distance, L12, +0.04) that fails at L18. The axes over composition. Slope, water and
settlement distance for every family. With 106 images the intervals are ±0.05–0.15 wide for these families; the content–geometry
null band is as wide as the observed increments. The gallery cannot decide whether configuration adds information about
camera-location covariates; it can say the effect, if any, is below ≈ 0.05 R² here.

**Negative (this gallery).** Combining layers does not help; the availability-only baseline carries nothing; the gallery pole is
not recoverable as one construct; the axes lower provider transfer to the pano set.

**Untested / unsupported.** Cross-capture consistency (no repeated captures); biogeographic region and LABES elements (support);
inter-region distance, 3-D betweenness (unmeasured); per-head part-to-part attention (not persisted); any human-perception
relationship (`not_run`); transfer from photographs to renders (not attempted); any claim about Switzerland beyond this
gallery's 106 pole images.

## 6. Which questions need finer measurements or upstream changes

- Depth layout inside parts (30-m transition band, within-part gradients): the eight-part summary loses it; the stored
  33 × 33 cell depths and labels support a patch-level configuration family without new extraction.
- Anything about repeated captures, viewpoint vs structure, or place-level distributions: needs images of the same place from
  independent captures (no upstream change; a population choice).
- Inter-region 3-D distance, 3-D betweenness: not measurable from the persisted outputs; would need per-part 3-D point summaries
  from MoGe (an upstream change to the extractor's persisted fields).
- Per-head part-to-part attention: not persisted (means and head SD only); an upstream change if head-level relations are wanted.
- Human perception: no data; the contract and study proposal exist.

## 7. Scale-up recommendation (evidence-backed; the decision is the user's)

1. **Do not widen extraction on the strength of the configuration families.** On the only supported independent outcomes
   available, spatial, relation and attention features add nothing detectable beyond composition at n = 106, and their null
   band is as wide as their increments. Widening would not change that reading unless the *outcomes* change (see 3).
2. **What a wider run would settle, and what it needs.** (a) *Cross-capture / place-level questions* (contract objective O5,
   the instrument's unsupported test): a population of places with ≥ 2 independent capture badges, drawn from the U4E8
   ledger (4.9 M rows, 40 k places), ordered by captures per place; no upstream code change. (b) *Configuration outcomes that
   are about the scene, not the camera location*: none exists in the repository; the human-judgment study (openness, enclosure,
   depth layering; contract in `downstream/human_interface.py`, sizing from a pilot) is the only route to a perceptual outcome,
   and camera-location covariates should not be expected to reward configuration. (c) *Within-part depth structure*: read the
   stored 33 × 33 labels and cell depths (no extraction change) before asking for finer parts.
3. **Upstream changes worth making before any expansion** (each an extractor change and a new generation): persist per-part 3-D
   point summaries (centroid, extent) for inter-region distance; persist per-head part-to-part attention if head-level relations
   are wanted; keep the ×1.25 band, tiers and unknowns exactly as now.
4. **Common semantic reference.** Build the frozen national DINO.txt reference once from the production population before
   any batch is scored (the streaming reference exists); score every batch against it; a refit is a new generation
   (`attention_training_data_contract_20260928.md` §10).
5. **Storage / runtime projection for a supervision store.** ≈ 0.2 MB per image without the redundant per-node association
   strings (≈ 0.4 TB compressed for the U4E8 population; the uncertainty is the atom-association share, which grows with
   retained cells); downstream features 0.05 s per image, harness ≈ 7 s per three models per outcome per seed at n = 106,
   linear in n. Extraction itself remains GPU-bound and gated as before (`attention_campaign_readiness_20260927.md`).
6. **Coverage requirement for an independent evaluation** (from the instrument's support rules): ≥ 20 independent 10-km
   groups per outcome with ≥ 80 % observed values; for classes, ≥ 5 members per class per training fold; for LABES, ≥ 30
   images in municipalities with ≥ 5 respondents; for provider transfer, ≥ 10 test and ≥ 20 training images per provider.
7. **Approvals and data still needed.** A ruling on the extraction population (repeated-capture set or full U4E8 / U8E8),
   `SG_GO` and the storage roots for any extraction; a decision to collect human judgments; no training go is requested by
   this run.

## 8. Decisive test on the 1,000-photograph pilot population (2026-09-29; Amendment 2; numbers in RESULTS 2026-09-29)

**What changed.** Ten times the gallery's size, drawn from the candidate population by strata rather than from axis poles,
217 independent 10-km groups in the primary 648-row population, repeated places and captures, biogeoregion and LABES
supported. Intervals on the family increments narrowed from ±0.05–0.15 to ±0.01–0.05.

**Decisive readings.**
- *Composition adds information about the camera's surroundings*: 8 of 8 covariates, ΔR² +0.08 to +0.54, seed-consistent,
  identical under four groupings and in the full population, and it transfers across most providers. This is information
  about the camera location, not the visible scene.
- *Spatial configuration, qualified relations and attention add none that is detectable*: 0 of 8 covariates at either
  primary layer; every increment lies inside the content–geometry null band or below zero; the largest seed-consistent
  effect that the intervals still allow is about 0.03 R². The registered verdict is "inconclusive" because δ was fixed at
  0.02 and single-seed intervals occasionally reach 0.1; the practical reading is that these families do not help predict
  camera-location covariates, and adding them lowers transfer to the Swiss pano provider.
- *Where configuration does carry information*: (i) it is place-stable across independent captures (within-place distance
  ratios 0.69–0.77 with intervals below 1; same-place nearest-neighbour rates 0.15–0.25 against 0.003), a property a
  future model can be trained on (contract objective O5); (ii) 12–70 % of the arrangement variance is not recoverable from
  content, most for the row–depth relation and the share of determined depth orders; (iii) direction 3 of the 2026-09-27
  release is a configuration direction (composition 0.53, with the spatial family 0.85); (iv) within images, where a part
  sits and how far it is predicts its content beyond the rest of the image (0.66 vs 0.33).
- *Eight parts keep the near / far / unknown layout* (held-out 0.96–0.98) but not the 30-m transition band (0.63) and
  explain no more cell-depth variance than a fixed 4 × 2 grid at layers 12–18.

**What remains unsupported.** Any perceptual claim (`human_validation: not_run`); LABES municipal shares (77 images; every
model within ±0.2 R², intervals ±0.3); separation of viewpoint from appearance inside the cross-capture consistency; the
gallery's isolated attention cell did not reappear.

**Reading against the goal.** Composition is a supervision-grade signal for camera-location covariates and for the release
directions; spatial composition is *represented* beyond content (redundancy, arrangement sensitivity, place stability,
direction 3) but does not *predict* camera-location or municipal outcomes beyond content. The instrument distinguishes the
two; the outcomes available cannot reward configuration except through direction 3 and place consistency. The next
question the data can answer is a scene-level one, which needs human judgments (contract in place) or a configuration-bearing
target; national extraction would not change this reading on these outcomes.
