> **2026-09-30:** the objective list (§5) and the place-contrastive objective O5 are superseded by
> `place_representation_contract_20260930.md`; the measurement grades, identity, masks, partitions and semantic-reference
> strategy of this document stand and are referenced there.

# Training-data and distillation contract for a spatially grounded landscape representation (proposed 2026-09-28; nothing trained)

Status: **proposal**, registered beside the downstream instrument (`attention_downstream_registration_20260928.md`) under
the user goal of 2026-09-28 19:16 (DECISIONS). It specifies what a future teacher–student model would consume, which
existing measurements are supervision-grade, how identity, masks, splits and objectives are handled, and what remains
excluded. It does not authorize national training or expanded extraction; the gallery evidence that qualifies each entry is
in `attention_downstream_assessment_20260928.md` once the bounded run completes.

## 1. Training units and identity

| unit | identity | relationships |
|---|---|---|
| photograph (518 view) | `global_index` + `image_uid` (native row; frozen manifest) | belongs to one capture badge (source × month × camera), one adaptive place, one municipality, lattice blocks at every scale |
| retained cell | (`global_index`, cell 0–63) with the E / C / U / invalid class from the frozen mask v1 | carries the lossless sparse atom code (ids + activations); the primary content evidence |
| patch | (`global_index`, patch 0–1088 of the 33 × 33 grid) | exact area overlap with cells; part label per layer; cell-level depth median, validity and normal |
| part (eight per layer) | (`global_index`, layer, heap 7–14) | **a supervisory summary, not an object**; area-rank canonical order for storage, never a feature |
| pair / triple | unordered part pairs (28), triples (168) per layer | qualified relations with denominators |
| capture | badge; finer sequence / pano identity where the provider gives it | groups near-duplicate views; the split key for capture separation |
| place | adaptive partition cell (`v2/partition`) | groups captures; within-place variation is a target, not noise |

Repeated captures of one place from independent badges are the only evidence that can separate stable structure from
viewpoint and appearance; the gallery has none (every badge unique), so this axis is untested until such data are assembled
from the corpus (the ledger has 4.9 M eligible rows in 40 k places; the place × badge cross-table gives the candidates).

## 2. Input and output tensors, coordinate frames

- **Image frame**: 33 × 33 patch grid of the 518 crop; positions normalized to [0, 1] (row down, col right); the E-support
  mask on patches (≥ 0.5 area in E cells). Aerial or map frames never enter the image tensors.
- **Content**: sparse atom activations per cell (uint16 ids, float16 activations; 32,768-atom ViT-L region dictionary,
  identity hashes pinned). Node-level activations are additive shares of the cell-level values (verified layer-invariant);
  a student that predicts cell-level atoms is not constrained by the eight-part display partition.
- **Geometry** (MoGe-3 t1369_r1, refine-1 pinned): cell log-depth medians with validity; per-part median distance, tier
  (metric / rough / order_only / no_depth by predicted distance and FOV knowledge), log-MAD; normals and the gravity frame
  (recorded Apple rig, MoGe up, or camera axes with a flag); rendered horizon where `level_by_construction`.
- **Attention**: CLS→part per head (16), part→part means with 16-head SD, non-E leakage share, removed CLS / register shares.
- **Semantics**: DINO.txt node vectors (aligned, int8 + scale) and the per-generation reference statistics; ranked terms are
  evidence, never targets (below).
- **Camera / capture**: source, FOV variant and knowledge, crop intrinsics, capture year-month, camera make / model where
  present, E / U / C counts, support patches.
- **Geographic anchor**: EPSG:2056 camera location and the derived place / block / municipality keys. **Coordinates anchor
  observations and define splits; they are not inputs to the content or composition heads**, so location cannot substitute
  for learning structure. A separate, clearly labelled geographic head may consume them for place-conditioned tasks.

## 3. Observation masks and confidence

Every measurement carries an availability mask and a reliability field; missing evidence is masked, never imputed:
depth (valid share ≥ 0.5, tier), orientation (normal-valid share, frame flag), horizon (rendered only), relations
(eligibility class per pair and triple), attention leakage (non-E share as a weight, not a filter), stream identity cosine
(≥ 0.995 by contract). Loss terms are weighted by the tier's DIODE error profile (median absolute relative error per
predicted-distance bin) so far / rough estimates count less; `no_depth` contributes nothing to depth losses.

## 4. Supervision grades of the existing measurements

| measurement | grade | basis |
|---|---|---|
| cell atom activations (sparse) | **supervision-grade** | lossless, layer-invariant, verified against the archive hash on every scene |
| part membership at four layers | supervision-grade as *structure*, not as objects | nested cuts on the E support; repeatability ARI 0.945 under a one-pixel shift (pilot) |
| cell / part depth with validity and tier | **reliability-tiered supervision** | certified MoGe-3 r1; tiers from DIODE profiles; unknown explicit |
| qualified depth order, boundary occlusion, ternary depth order | reliability-tiered supervision with denominators | measured on valid pairs only; occlusion needs boundary evidence |
| image-plane arrangement (positions, adjacency, betweenness residual) | supervision-grade (exact on the grid) | never 3-D betweenness |
| orientation classes, horizon relation | conditional supervision (frame- and horizon-dependent) | frame flag; 704 of 3,392 gallery nodes have no rendered horizon |
| directed attention with head SD | **auxiliary signal only** | model-internal; tests whether it adds information; never a target of "what people look at" |
| DINO.txt node vectors | supervision-grade *vectors* (aligned space) | comparable across generations only through the common reference strategy below |
| DINO.txt ranked terms, captions | **context only, excluded as targets** | associations, not validated labels; gallery-conditional reference |
| 256 exact directions | reconstruction target / interpretation frame | same atoms; not independent |
| STL types, biogeoregions, geodata covariates, LABES | **external evaluation only**, never training targets | independence audited per outcome; camera-location covariates ≠ visible scene |
| human judgments | absent (`not_run`); when collected, evaluation only, never training targets in the first generation | contract `downstream/human_interface.py` |

## 5. Candidate learning objectives and their failure modes

| objective | what it teaches | failure mode to test |
|---|---|---|
| O1 cell-atom reconstruction from a set/graph encoder over patches (masked) | content at fine detail | trivially solved by memorising atoms per patch embedding; test with held-out places and with the content–geometry control |
| O2 arrangement prediction: from content tokens without positions, predict part positions / band shares / depth order | whether composition is encoded beyond content | collapse to priors (lower part nearer 85 %); compare against the position-only and content-only baselines of the instrument |
| O3 view-conditioned geometry: predict cell log depth and orientation given camera FOV / frame | geometry as a property of the space | invalid depth treated as far; use tier weights and the unknown band |
| O4 relation consistency: pairwise qualified order / occlusion from the pair's latent codes | relational structure | leakage of the depth channel into inputs; keep depth out of the inputs of O4 |
| O5 cross-capture agreement: same place, independent badges → stable component agrees, view component free | stable structure vs viewpoint / appearance | unavailable until repeated-capture data exist; full viewpoint invariance would erase composition, so use view-conditioned or equivariant components |
| O6 semantic alignment: node vectors → DINO.txt aligned space | language access without word targets | overfitting to the gallery-conditional reference; use the common reference |

Teacher reconstruction is one criterion; a good reconstruction is not geographic meaning or human relevance. Conversely, no
gain on one survey outcome does not refute spatial learning.

## 6. Missing or conflicting teachers

Depth vs ground-geometry conflict (96 gallery pairs): recorded as a conflict flag, both retained, no arbitration in the loss.
No rendered horizon: horizon terms masked; MoGe horizon kept as camera metadata only. Camera-axes frame: orientation terms
down-weighted (flag). Attention leakage > 0.05 on a part: the part's attention terms are weighted by 1 − leakage. A teacher
absent for a whole generation (e.g. words not scored) leaves that objective out for that generation; nothing is
back-filled from another generation.

## 7. Leakage-safe partitions

Splits are made on **place → capture → image** in that order: a place is entirely in one split; within a split, capture badges
never straddle folds when a capture-level test is run. Geographic folds at 10-km blocks (5 / 25-km sensitivities) as in the
instrument; a provider-held-out split for transfer; no image of a pano / sequence in two splits. All normalizers, SVD /
PCA, vocabularies and reference statistics are fitted on the training split only.

## 8. Multiscale pooling and set representations

Patch tokens with positions (33 × 33) → cells (8 × 8, exact overlap) → parts (eight per layer, four layers, canonical by
area rank but permutation-invariant pooling) → image → capture → place. Place-level representations are **distributions**
(sets of image codes with capture weights and support counts), never a single averaged embedding; the aggregation adapter's
three estimands (image-weighted, capture-balanced, area-oriented) and the within-place dispersion are the pooled outputs.

## 9. Information-retention and compression evaluations (to run on every generation, as in the instrument)

Cell-level band shares recovered from the pooled representation (held-out R²), variance of cell log depth explained by
parts vs content-free grids, composition SVD retained variance by rank, held-out prediction of part role shares from
geometry + other-part content, qualified depth order from content, retrieval judged by quantities outside the tested
feature, arrangement-change sensitivity under the content–geometry swap. Any compression that drops the cell-level
recovery below the eight-part level is reported as a loss.

## 10. Common, versioned semantic-reference strategy

DINO.txt CSLS scores depend on the reference population (mean, covariance, term hubness). The gallery used its own 848-node
reference; the pilot used the calibration half; the smoke a 12-image root. **Rule:** every generation records
`reference_id = (schema, reference population definition, checkpoint shas, vocabulary digests, csls_k, min_ref)`; scores are
comparable only within one `reference_id`; a batch scored against a different reference is a different generation and is
never merged, ranked or aggregated with another. For expansion, one **national reference** is built once from the
production population (the streaming exact reference already implemented in `scene_graph_words.py`) and frozen; later
batches are scored against that frozen reference, and any refit creates a new `reference_id` with a re-scoring of all
batches before comparison. Node *vectors* (aligned space) are reference-free and remain the numerical foundation.

## 11. Design-application readiness (what the representation could support, not what it proves)

- **Compositional precedent retrieval**: nearest neighbours under composition + spatial families, with the independent
  judgments of the instrument as the check; results are observed environments, not recommendations.
- **Local-character analysis without suppressing diversity**: place-level distributions with within-place dispersion and
  support; a place is described by its spread, not its mean alone.
- **Multiscale contextual comparison**: the same image codes aggregated at place / 5 / 10 / 25 km with support status.
- **Design alternatives**: only after a separate validation of photograph → render transfer; not assumed.
- **Prevalence ≠ desirability**: no objective or output ranks configurations by frequency as quality.

## 12. Storage and runtime projection for a supervision store (per eligible image, from the gallery generation)

Measured on the gallery: graphs 59 MB / 106 images (0.56 MB per image, of which the full atom-to-node association table is
the bulk: 12,025 rows per image), store 14 MB / 106 (0.13 MB), words 1.6 MB / 106, input views 44 MB / 106 (not needed for
training). A training store that keeps cell-level sparse codes (already in the flat archive), part labels, cell depth /
validity / normals, part vectors and the relation tables **without** the redundant per-node atom association strings is
≈ 0.2 MB per image; for the 4.9 M-row U4E8 population ≈ 1 TB before compression, ≈ 0.4 TB with parquet compression of the
association lists. Extraction runtime scales with the upstream extractor (GPU-bound; the gallery's 106 images took the
`run_status` interval of the driver, MoGe dominant); the downstream features cost 5 s per 106 images on 4 CPU threads
(≈ 0.05 s per image), the harness ≈ 7 s per three models per outcome per seed at n = 106 and scales roughly linearly in n.
Uncertainty: the association-table share depends on U / E composition (more retained cells → more rows).
