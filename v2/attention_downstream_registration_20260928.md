# Attention scene graphs, downstream instrument: node-invariant comparison, support-aware aggregation and incremental-value evaluation (registered 2026-09-28 19:20, before any outcome was examined)

Input: the verified gallery generation (`mapped_directional_galleries_U4E8_20260928/`, schema `scene_graph_v2_20260928`);
audit `attention_downstream_field_audit_20260928.md`. Code `graph_pipeline/attention_lane/downstream/` (version
`sg_downstream_v1_20260928`), outputs `scene_graph_campaign/downstream/gallery_U4E8_20260928/`. The upstream generation is
read only; its `verify_complete.json`, code hashes, selection receipt, atom-dictionary hashes and word-reference identity are
pinned in every downstream receipt and a mismatch refuses to run. Heavy work: none (106 images; CPU, thread-capped); the
memory-gated queue is used only if a stage needs more than 8 GB.

**Three statuses are kept separate and never merged:** `engineering` (invariances, known answers, synthetic recovery),
`empirical` (incremental value on independent outcomes with grouped holdouts), `human_validation` (external judgments;
`not_run` until genuine data are imported). A complete feature table produces no empirical receipt; a synthetic pass produces
no empirical or human claim.

## 1. Questions and estimands

Q1 Do the spatial configuration, qualified relations and attention families of a photograph's scene graph carry reproducible
information about independent quantities beyond (a) capture nuisance, (b) its landscape-atom composition and (c) the existing
256 exact directions? Estimand: the out-of-fold increment in explained variation (ΔR², or Δ balanced accuracy for classes)
between nested models fitted on identical training folds and scored on identical held-out images, with uncertainty at the
independent-group level.
Q2 Which family carries the increment (single-family additions and drop-one ablations on the same folds)?
Q3 Do eight-part summaries retain arrangement information at all: does the instrument distinguish identical compositions in
different arrangements (engineering, synthetic and real invariances), and how much within-image variation is lost relative to
the stored 33 × 33 labels and cell depths?
Q4 Can the image-level representations be aggregated to geographic units with explicit support, and what does the existing
eligibility rule do to coverage by provider, geography and landscape context (assessed, never changed)?

The gallery answers Q3 and Q4 as engineering; Q1–Q2 only as far as the outcome-support rules below allow. A negative,
inconclusive or unsupported reading is an acceptable result.

## 2. Feature families (per image, per layer; node labels never enter any feature)

Every family is a function of the multiset of parts / pairs / triples, so a renumbering of the eight parts leaves it unchanged
(tested). Continuous quantities stay continuous; qualified bands are additional columns; unavailable evidence is an explicit
`unknown` share or count, never zero or a far distance.

- **A composition** (per image, layer-invariant): sparse 32,768-atom vector; weightings `activation` (sum of the parts' area-
  weighted activations = the atom's mean activation over its firing cells under E support), `presence` (fired), `area`
  (overlap share of the image support); role masses (5). Retained atoms: all firing atoms of the image (11,667 distinct in the
  gallery). Dimensional reduction: truncated SVD on log1p(activation), rank chosen inside training folds from {8, 16, 32},
  retained-variance reported; never fitted on held-out rows. Existing axes: the 256 exact direction scores, z-scored with the
  release's per-direction mean / sd (a fixed published transform, not fold-dependent), family `axes`.
- **B spatial configuration**: area-weighted mean and dispersion of normalized centroid row / col, extent, fragmentation;
  depth: area shares of near / transition / far / unknown bands, area-weighted mean and sd of log distance over valid parts,
  range, count of valid parts, mean dispersion (log-MAD), tier shares (metric / rough / order_only / no_depth), row–depth and
  col–depth area-weighted correlations (valid parts), horizon shares (above / below / straddles / unknown), orientation shares
  (up / towards / sideways / down / mixed / unknown), frame flag (camera-axes), ground-consistency (|log ground_geometry −
  log ground_moge| mean where both exist); content × position coupling: for each role mass, its mass-weighted mean row,
  col, log distance and unknown-depth share; and, inside folds, the bilinear pooling Σ_j a_j · (P c_j) ⊗ g_j with P the
  fold-fitted composition projection, c_j the part's atom vector, g_j its geometry vector (row, col, log distance, valid flag).
- **C relations** (each statistic with its eligible denominator and unknown count as columns): adjacency count and boundary
  length, semantic cosine of touching vs non-touching pairs (and their difference), shared-atom rate; qualified depth order:
  eligible pairs, determined, indeterminate, share of determined pairs where the lower-in-image part is nearer and where the
  left part is nearer; occlusion: pairs with boundary evidence, occlusion boundaries, determined occlusions; ternary: valid
  triples, depth-between share, mean image-line residual of between vs not-between triples; role × role sparse relation table
  (boundary length and nearer-counts by ordered role pair, mass-weighted); an atom-pair evidence store (top-16 atoms of each
  part, sparse observed pairs with relation labels) kept for inspection, never expanded to a dense 32,768² matrix.
- **D attention** (directionality and head dispersion preserved): area-weighted self-attention share, off-diagonal mass,
  asymmetry index Σ|a→b − b→a| / Σ(a→b + b→a), mean head SD, row-entropy (area-weighted), attention on touching vs
  non-touching pairs relative to area expectation, attention from nearer to farther vs farther to nearer among determined
  pairs, attention-weighted mean receiver log distance minus area-weighted, CLS: mass entropy over parts, mass on near /
  transition / far / unknown bands, mass-weighted role shares (what the CLS mass rests on), CLS head dispersion, removed
  (CLS / register) shares, non-E leakage share (as nuisance).
- **E layers**: every family is built for each of 6 / 12 / 18 / 24; the primary reporting layers are 12 and 18 (registered
  before this work); the combination is one row per image concatenating the four layers (image identity kept, n = 106 not
  424); cross-layer redundancy = the correlation of each feature between layers, reported. No layer is chosen on held-out
  outcomes; every layer's result is shown.

## 3. Eligibility rule (existing, unchanged)

U ≤ 4 & E ≥ 8 & inside the STL-covered Swiss domain (ledger U4E8). Its consequences on the 320 candidates are reported by
provider, geography (block, canton, biogeographic region) and STL context, with the 320 as denominator.

## 4. Geographic aggregation (adapter, configurable)

Units: adaptive place (`v2/partition`), lattice blocks 1 / 5 / 10 / 25 km on the release lattice (origin E 2483 km, N
1072 km), municipality (BFS via `muni_key`), STL type. Estimands per unit and feature: image-weighted mean, capture-balanced
mean (each source × month × camera badge weight 1), area-oriented mean (each finer unit weight 1 inside a coarser unit);
within-unit sd, min, max and n. Support columns: candidates, eligible, ok scenes, independent captures, providers, valid-depth
node share, capture years (min / max / distinct), FOV variants, camera makes. Status per unit: `empty` (no candidate),
`excluded_only`, `insufficient` (fewer than the configured minimum independent captures, default 3), `observed`. No value is
written for `empty` / `excluded_only` units; `insufficient` units carry their values flagged. Photographic frequency is never
read as population exposure; no interpolation into unsupported units.

## 5. Independent outcomes and their support rules (audited before any fit)

| outcome | independence | support rule for an empirical receipt |
|---|---|---|
| camera-location geodata: elevation, slope, log1p building density 250 m, log1p road density 250 m, log1p nearest building / forest / water / settlement distance (`geodata_enriched.parquet`, swissTLM3D / swissALTI3D / GWR) | independent of the imagery; describe the camera location, not the visible scene | ≥ 20 independent groups at the primary grouping; ≥ 80 % non-missing; non-constant |
| biogeographic region (6 classes) | independent of the imagery; old copy served as an atlas covariate (characterization only) | every class present with ≥ 5 images in every training fold; ≥ 20 groups |
| LABES 2020 municipal element shares | independent; municipal, not perceptual | ≥ 30 images in municipalities with ≥ 5 respondents; else `unsupported` |
| existing 256 directions | **not** independent (same atoms) | reconstruction / interpretation target only; reported separately, never as validation |
| gallery direction / pole | selection variable | reconstruction only, qualified |
| STL type | selection-involved | context only; no model |
| human judgments | none exist | `not_run` |

Municipal associations are never read as perception of a photograph; no perceptual outcome is built from DINO.txt terms or
captions.

## 6. Splits and leakage controls

Primary grouping: 10-km lattice blocks; sensitivities: 5-km blocks, 25-km blocks and adaptive places. 5 outer folds
(GroupKFold by group), 3 fold-shuffle seeds (20260928, 20260929, 20260930). Provider-transfer: train on all sources but one,
test on the held-out source, only where both sides have ≥ 20 images and the test source ≥ 10 (reported as unsupported
otherwise). Overlap checks: distinct `sample_key` base identities (pano faces), nearest-neighbour distance, identical
`image_uid`; every fold's composition (groups, images, sources) is written. Preprocessing (log1p, standardization, SVD
rank, ridge strength, logistic C) is fitted inside training folds by inner GroupKFold (3 folds). Uncertainty: group
(block) bootstrap of the paired out-of-fold differences, 500 resamples, percentile 95 % intervals; nodes and layers are never
replicates.

## 7. Model ladder, baselines, ablations

M0 controls: source one-hot, FOV variant, FOV known, capture year, E, U, C, support patches, mean non-E attention share
(nuisance). M1 = M0 + composition (SVD-k). M2 = M1 + axes. M3 = M2 + spatial. M4 = M3 + relations. M5 = M4 + attention.
Single additions on M2: +spatial, +relations, +attention; drop-one from M5. Learner: ridge regression (strength from
{10⁻²…10⁴}, inner CV) for continuous outcomes; multinomial logistic (C from {10⁻²…10²}) for classes with balanced accuracy.
Simple regularized models only in this pass; no flexible learner is registered. Missingness-only baseline: M0 + availability
indicators (valid-depth share, count of parts with depth, frame flag, horizon availability) without any measured value.

## 8. Negative controls (real tables; seeds as above; each preserves / destroys as stated)

| control | preserves | destroys | expected |
|---|---|---|---|
| node renumbering (random permutation of the eight parts per image × layer, applied consistently to nodes, pairs with a < b re-canonicalized and directed fields swapped, atoms, triples) | everything | nothing | every feature identical (invariance, not a destruction control) |
| joint record reordering (row shuffles of all tables) | everything | nothing | identical |
| content–geometry reassignment (per layer: image i keeps its atom rows and the parts' area ranks; its part geometry, pair geometry / relations and attention come from another image j, parts matched by area rank; a derangement across images) | composition exactly; the marginal distributions of geometry, relations and attention | the association of content with arrangement | spatial / relation / attention increments collapse toward the machinery's null |
| qualified-relation reassignment (per image × layer: permute depth-order / occlusion / boundary labels among pairs of the same eligibility class) | every denominator and unknown count | which pair carries which relation | count features identical; coupling features change |
| attention reassignment (per image × layer: permute the off-diagonal directed weights among ordered pairs; diagonal and head SDs travel with their entries) | total mass, self-attention, weight multiset | correspondence to part pairs | attention–geometry couplings change; mass features identical |
| missingness / capture-only baseline | — | — | reveals availability- or provider-driven gains |
| grouped outcome rotation (outcomes concatenated in group order and rotated by a random offset across groups) | within-group dependence | outcome–feature link | increments within the null band |

## 9. Reading rules (fixed now)

- `engineering passed`: all invariance tests pass to 10⁻⁹; known-answer tests pass; synthetic planted arrangement signal is
  recovered (ΔR² interval excludes 0) and the composition-only synthetic shows no systematic gain (interval covers 0).
- `empirically useful (gallery, outcome-specific)`: for a supported outcome, ΔR² of the family's addition has a block-bootstrap
  95 % interval excluding 0 at the primary grouping, the same sign under both block sensitivities and all three seeds, and the
  real increment exceeds the 95th percentile of the content–geometry reassignment and grouped-rotation nulls. No universal
  threshold: the effect size is reported with its interval; the practical reading is outcome-specific and stated beside it.
- `inconclusive`: supported outcome, interval covers 0.
- `unsupported`: the outcome fails its support rule, a metric is undefined, or fewer than 20 groups exist; reported as such,
  never as 0.
- `human_validation: not_run` until an external judgment file passes the importer.

## 10. Human-validation interface (built now; no data)

Input contract (`downstream/human_interface.py`): study id, construct id and verbatim wording, unit (image `global_index` +
`image_uid`, or place cell id), response type (scalar / pairwise / rank), response, respondent id (anonymized, salted hash by
the collector, never re-identifiable here), repeat index, presentation condition (device, size, crop, duration, order),
in-place vs photograph judgment flag, consent / access restriction, provenance. The importer validates, joins to the gallery
identities and reports counts; without a file the status is `not_run`. Proposed future study (FUTURE_WORK): narrowly
defined constructs (perceived openness, enclosure, depth layering) on photographs, size from a pilot's inter-rater
reliability and the precision needed on a correlation with the instrument's band shares.

## 11. Receipts

`audit.json`, `features.receipt.json`, `engineering.receipt.json`, `aggregate.receipt.json`, `empirical.receipt.json`,
`human_validation.receipt.json`, `report/index.html`; each with input fingerprints (verification sha, selection sha, code
hashes, atom dictionary hashes, vocabulary digests, word-reference checkpoint shas), downstream code sha256, feature
definitions version, seeds, fold assignments, outcome provenance, support / exclusions / missingness, and completion or
unsupported reasons. Runtime, memory and output size are measured and written.

## Amendment 1 (2026-09-28 19:30, before any gallery outcome was examined; user goal of 19:16 in DECISIONS)

**Representation tests** (added family, `downstream/representation.py`), each with an independent judgment:
- *Composition-sensitive retrieval*: 5 nearest neighbours per image under composition (in-fold-free SVD-32 cosine on log1p
  activation), spatial-only and composition + spatial distances (standardized); judged by neighbour agreement on quantities
  outside the feature being tested: the cell-level depth band shares from the store (33 × 33 medians), the camera-location
  geodata, and the direction / pole label; reported against the random-pair baseline; counterexamples = the pairs nearest in
  composition but farthest in cell-level depth structure, listed for inspection with their input views.
- *Held-out prediction of region content without leakage*: per part, its role shares predicted from its geometry (position,
  area, log distance, band, horizon, orientation) plus the composition of the *other* parts of the same image (SVD, fitted in
  folds); baseline = the other parts' composition alone; grouped by 10-km block. Qualified depth order of a pair predicted from
  the two parts' image positions (baseline) plus their compositions (increment).
- *Recoverability of local information*: cell-level band shares predicted from the eight-part spatial family (held out by
  block); the share of cell log-depth variance explained by the eight parts per layer against content-free eight-region grids.
- *Cross-capture consistency*: supported only where an independent correspondence exists (shared pano / sequence / place with
  ≥ 2 captures); the gallery has none → `unsupported`, with the missing evidence named.
- *Sensitivity to arrangement change*: distance between an image's spatial family and its content–geometry-swapped version
  relative to inter-image distances; composition distance must be 0 for the same pairs.
- *Compression loss*: retained variance of the composition SVD and of the spatial family PCA by rank; held-out recovery of the
  cell-level band shares as a function of rank.

**Synthetic null reading rule, corrected**: "no systematic gain" means the increment's interval does not lie above 0 (the ridge
learner pays for uninformative features, so a small negative increment is the honest null, not a defect).

**Training-data contract** (`v2/attention_training_data_contract_20260928.md`): proposed, not trained; classifies every
measurement as supervision-grade, reliability-tiered, context-only or excluded, with the identity, tensor, mask and split
rules; a common versioned semantic-reference strategy for future batches (a batch scored against a different DINO.txt
reference is a different generation and never silently comparable).

## Amendment 2 (2026-09-29 10:34, registered before any pilot-population result exists; user authorization ~10:25 "GPU re-extraction", remote control): the decisive test on the 1,000-photograph pilot population

**Why.** On the 106-image gallery every configuration increment was inconclusive because the intervals (±0.05–0.15) were as
wide as the content–geometry null band. The pilot population is ten times larger, drawn from the candidate population by
source × U × E × mask-topology strata rather than from axis poles, has 274 ten-km groups, repeated places (313 images share a
place) and capture badges (163 share a badge), all six biogeographic classes with ≥ 20 images and 123 images in
municipalities with ≥ 5 LABES respondents. Its intervals will be roughly three times narrower.

**Input.** `scene_graph_campaign/pilot_population_U8E8_20260929/`: the corrected production extractor (schema
`scene_graph_v2_20260928`, MoGe-3 r1, original + E filter) on the 1,000 pilot rows as a scoped root (rule U8E8 admits all;
`candidates.eligible_U4E8` marks the 648 rows of the existing primary rule), then reference / words / assembly / gallery-scope
verification exactly as for the directional gallery. Nothing of the corpus beyond these rows is extracted. **Primary analysis
population = the 648 U4E8-eligible rows** (the existing rule); the 352 U 5–8 rows are a sensitivity population at layer 12.

**Design (unchanged from sections 5–8 except as stated).** Same families, ladder, learners, in-fold preprocessing, 10-km
primary grouping with 5-km / 25-km / adaptive-place / capture-badge sensitivities, three seeds, 500 group-bootstrap resamples;
full ladder at layers 12 and 18, ladder only at 6 / 24 / combined; controls at layer 12; representation tests at 12 and 18.
Outcomes: the eight camera-location covariates; biogeographic region (6 classes; support rule §5); **five LABES elements fixed
now by prior national evidence** (the largest held-out visual R² in `external_evidence/labes_2020/element_tests.parquet`,
capture unit, ≥ 3 respondents): f30009 Berge und Täler, f30004 Wiesen, Äcker und Felder, f30014 Bauernhöfe und Ställe,
f30005 Wald, f30019 Hochhäuser (municipal shares; images in municipalities with ≥ 5 respondents; ≥ 30 required); the four
leading directions as reconstruction targets. The gallery pole is dropped (not defined for this population).

**Added tests.** *Cross-capture consistency* (now supported): for places with ≥ 2 images from distinct capture badges, the
ratio of within-place to between-place feature distance per family and the rate at which an image's nearest neighbour comes
from its own place, against the chance rate, with place-bootstrap intervals; the same for image pairs within 100 m. *Within-image
redundancy*: held-out R² with which composition alone (SVD, in fold) predicts the arrangement targets (cell-level near / far /
unknown shares, area-weighted mean log distance, row–depth correlation, determined-pair share) at 10-km groups; the share of
arrangement variance recoverable from content, reported with intervals, no binary.

**Decision rules (fixed now).** δ = max(0.02, the 95th percentile of |Δ| under grouped outcome rotation at this n), computed
per family from the run and written into the receipt before the readings.
- A family **adds information** about an outcome when every seed's 95 % interval of its increment lies above 0 at both primary
  layers, the sign holds under every sensitivity grouping, and the increment exceeds the 95th percentile of the content–geometry
  and rotation nulls.
- A family shows **no detectable information at δ** when every seed's interval lies entirely inside (−δ, δ) at both layers.
- Otherwise the outcome stays **inconclusive**, with the interval reported.
- Family verdict on the camera-location covariates: *adds information* if it does so for ≥ 2 of the 8; *no detectable
  information at δ* if that holds for ≥ 6 of the 8 and none adds; else inconclusive. Biogeoregion and LABES are read per
  outcome only. The verdicts are about camera-location and municipal outcomes, never about perception.

**Not changed.** Eligibility, masks, models, extractor settings, the seven distinctions, the population caveat (the pilot is a
stratified validation sample of the candidate population, not a random sample of Switzerland), `human_validation: not_run`.
