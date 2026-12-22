# Place representation through content and spatial arrangement: revised model design and training-data contract (2026-09-30; proposal, nothing trained)

Supersedes the objective list (§5) and the place-contrastive objective O5 of `attention_training_data_contract_20260928.md`; that
document's measurement grades (§4), identity rules (§1), masks (§3), partitions (§7) and semantic-reference strategy (§10) stand
and are referenced here. Authorisation (user, 2026-09-30, clock 00:49): design revision, implementation planning and bounded
engineering tests on existing outputs; no training, no extraction, no harvest, no website change. The first experiment is
registered separately in `place_representation_experiment1_registration_20260930.md`. Every claim below about an existing
measurement was checked against the code and receipts named in §2; everything under §3–§8 is proposed.

**Hypothesis under investigation.** A useful representation of place can learn recurring relationships among content at
immediate, surrounding and distant scales, while preserving the particular arrangement, viewpoint and uncertainty of each
observation. Location indexes observations and provides context; geographic identity is not the prediction target; two distant
locations with similar arrangements are compared, never declared the same place; recurrence is descriptive, not a norm.

## 1. What the revised design represents (concise)

A photograph is a view-dependent observation. Its representation has three layered parts, all kept:

1. **Observed arrangement** — a set of cell latents (64 exterior cells of the 8 × 8 grid, or the 1,089 patches where kept) that
   carry content *and* position *and* camera-centred depth evidence, encoded together. The encoder never sees the scene without
   spatial evidence; what it learns to fill in is *withheld* evidence (§4), so a scene with the same content in another
   arrangement has different cell latents and a different pooled code (tested, §8).
2. **Recurring structure** — a learned dictionary of *relational patterns* (§6): each observation expresses several patterns to
   graded degrees; a pattern is a soft configuration of content roles across the three camera-centred distance ranges and their
   relations (adjacency, depth order, occlusion, framing). Patterns are discovered from the measurements, not named.
3. **Observation-specific detail** — the residual between the observation's cell / part latents and its pattern mixture,
   explicitly kept as part of the code and reconstructed from it (§7), so rare and deviant arrangements remain representable
   and a pattern mixture never replaces the observation.

Across observations, places are **distributions of observation codes with support** (§7 level 5), never one averaged vector.
Zürich and Biel share the encoder, the pattern dictionary and the semantic space, so codes and pattern expressions are
comparable across cities by construction (§7); whether patterns transfer is a test (§8), not an assumption.

## 2. Audit: what exists, what is derivable, what is assumed, what is missing (verified 2026-09-30)

| quantity | status | where verified |
|---|---|---|
| sparse atom activations per 8 × 8 cell (lossless), dictionary identity hashes | **measured** | flat code archive + `AtomArchive.provenance` in every scene receipt |
| reference-free aligned 1,024-d vector per 8 × 8 cell, corpus-wide | **measured** | patch stream sidecar (`corpus_pass.stream_sidecar_rows`, int8 + scale; identity cosine ≥ 0.995 enforced per scene) |
| per-part aligned and raw 1,024-d vectors (int8 + scale) | measured | store `al_q / al_s / raw_q / raw_s` |
| part labels per patch at four layers (33 × 33), part support counts | measured | store `labels`, `cnt` |
| cell depth medians, validity, normals (33 × 33) | measured | store `cell_depth / cell_valid / cell_normals` |
| per-part depth median, log-MAD / IQR, tier, valid share; ground-geometry check | measured | store; tiers in `corpus_pass.CFG['metric_tiers']`: metric ≤ 45 m with FOV known, ≤ 30 m with FOV estimated; rough ≤ 100 m; order-only beyond; no depth < 50 % valid |
| depth reliability by true distance | measured on DIODE outdoor (446 images): median abs-rel 0.09–0.10 at 10–30 m (FOV given), 0.13–0.19 at 30–100 m, 0.22 at 0–10 m; δ1 0.80–0.85 at 10–30 m | `depth_reliability_t1369_r1/summary.json`, profile in CFG |
| **near-field reliability (< 3 m)** | **checked 2026-09-30 on the 8 images with stored ground truth: predictions 4–30 × too far below 2 m (δ1 = 0), median abs-rel 0.19–0.42 at 3–10 m; the sub-2 m pixels are LiDAR near-range samples, 27,039 in all** | `depth_reliability_t1369_r1/near_field/near_field_check.json` |
| directed part-to-part attention (mean over 16 heads) with head SD; CLS→part per head; leakage share; removed shares | measured | store `pp / pp_sd / cls_part / nonE_share / cls_removed / patch_removed` |
| per-head part-to-part attention; patch-level attention maps | **missing** (not persisted) | store shapes |
| qualified relations: adjacency, depth order (×1.25 band, tiers ≤ rough), boundary occlusion, ternary depth-between, image-plane betweenness | measured with denominators | edges / relations tables (`scene_graph_assemble*.py`) |
| DINO.txt scores per node | measured, **reference-dependent** (CSLS against the generation's own node reference; comparable within one `reference_id` only) | `scene_graph_words.py`, nodes `word_reference_count` |
| DINO.txt aligned node vectors | measured, reference-free | store `al_q` |
| camera frame: FOV known / estimated, crop intrinsics, gravity source (Apple recorded / MoGe / camera axes), rendered horizon where level by construction | measured | `camera_json` |
| capture identity | month × source × camera badge for every row (**weak**: a Zürich pano month badge holds up to 872 images); **Mapillary sequence id derivable for 100 % of the city Mapillary rows** from the 2026-07 census (Zürich 3,840 sequences, median 11 images; Biel 304) | census join checked 2026-09-30 |
| independent groups inside the footprints | Zürich 5 km: 36 one-km blocks, 119 half-km, 418 quarter-km; Biel 15 km: 228 one-km, 677 half-km | candidates audit 2026-09-30 |
| co-visibility / correspondence between captures | **missing** (no poses, no matching); co-location is not correspondence | — |
| inter-region 3-D distance, world-space feature locations | **missing** (no calibration chain) | — |
| human judgments | absent (`not_run`) | — |

Assumptions that remain assumptions: the camera-centred ranges as an organisation of learning (§5); the ×1.25 band as the
depth-order tolerance; the eight parts as a supervisory summary of content-bearing regions.

## 3. Inputs, outputs, coordinate frames

- **Unit** = one photograph (native `global_index`, `image_uid`); capture identity = Mapillary sequence where derivable, else the
  month badge, recorded as `capture_id` with its kind; place = adaptive cell id and lattice block ids, carried as **indexes only**.
- **Tokens** = the retained exterior cells (E class, ≤ 64): per cell, the sparse atom vector (32,768, activation), the aligned
  1,024-d cell vector, the normalized position (row, col in [0, 1]), the cell depth median (log metres) with validity, tier and
  dispersion, the cell normal in the gravity frame (or camera axes with a flag), and the range weights of §5. Patch tokens
  (33 × 33) enter only through the part labels and the boundary evidence; a patch-level variant is a later option.
- **Camera-frame conditioning** = FOV known / estimated, crop HFOV, gravity source, rendered-horizon row where available,
  provider and FOV variant. Coordinates never enter the encoder.
- **Outputs** = cell latents (n_cells × d), part latents (8 × d per layer, pooled permutation-invariantly from cells by the
  part labels), an image latent (d), a pattern-expression vector (K, non-negative, summing to ≤ 1 with an explicit "unexplained"
  remainder), and a residual latent (d). d and K are benchmark choices (§10).
- **Masks** on every token and target: availability (depth valid, normal valid, horizon rendered, tier), leakage weight
  (1 − non-E share of the part), and the training-time withholding masks of §4.

## 4. Arrangement learning: withhold evidence, keep the rest, state what each head sees

The earlier "remove all positions, predict arrangement from content" objective is withdrawn: without spatial evidence a model
can only learn content-conditioned arrangement priors. It survives as an explicit *prior head* used to measure how much of an
observed arrangement is typical (§8, "observed vs typical").

Training is masked reconstruction over a scene with most of its evidence intact. Each step draws one of four withholding
schemes on a random subset of tokens and reconstructs the withheld evidence from the rest of the scene:

| scheme | withheld from the masked tokens | still visible on them | still visible on the other tokens | head | target | identifiable because |
|---|---|---|---|---|---|---|
| A content | atom vector, aligned vector | position, depth, normal | everything | H_content | atom activations (sparse), aligned vector | neighbours' content and the token's own geometry constrain it |
| B position | position (row, col) | content, depth, normal | everything | H_position | position | neighbours' positions and the token's depth / content constrain it; parts' adjacency graph supplies order |
| C geometry | depth, normal, tier | content, position | everything | H_geometry | log depth (tier-weighted), normal class, unknown flag | position, content and neighbouring depths constrain it |
| D relations | the pair / triple labels of the masked parts | all token evidence | everything | H_relations | qualified depth order, boundary occlusion, adjacency, depth-between | reconstructed from the parts' geometry and content |

Leakage control: a head never receives the quantity it predicts, on the masked tokens or through a derived feature of them
(range weights are recomputed from visible depth only; the relation head sees no pair label of a masked pair). Masking rates
and the mixture of schemes are benchmark choices (§10). The targets are exactly the existing measurements with their masks;
unknown depth is a class, never a value.

**Auxiliary prior head** (not a training objective for the encoder's arrangement): from content tokens with positions and
geometry replaced by learned placeholders, predict the part positions and band shares. Its accuracy is the "typical
arrangement" baseline; the gap between the masked-reconstruction heads and this prior on identical-content pairs is the
evidence that the encoder holds the *observed* arrangement (§8).

Attention inside the encoder is a mechanism, not a claim: nothing here asserts that the student's attention learns the
measured relations; the relation head and the tests do that work.

## 5. Camera-centred distance ranges as an organising principle (testable, not a boundary)

Cutting and Vishton (1995, "Perceiving layout and knowing distances", in Epstein & Rogers, *Perception of Space and Motion*,
pp. 69–117) partition egocentric space by where nine depth cues (occlusion, relative size, relative density, height in the
visual field, aerial perspective, motion perspective, binocular disparity, convergence, accommodation) change in relative
effectiveness: personal space to about 2 m, action space 2–30 m, vista space beyond 30 m. Three cautions follow from the source:
the partition is about cue effectiveness, not fixed borders; it describes a standing observer, not a vehicle-mounted camera; and
a photograph offers only the pictorial subset of the cues (no disparity, convergence, accommodation or motion), so the ranges
are used here as a candidate organisation of *learning*, not as a measurement of perception.

**Implementation.** Each cell with valid depth gets three soft range weights from a logistic transition around two centres
(default 2 m and 30 m, widths ×1.25 in log depth, matching the ×1.25 band); a cell with unknown depth has weight 1 on an explicit
`unknown` range. Continuous log depth stays a token feature beside the weights. Range-aware pooling produces per-range part and
image summaries and *cross-range* relation features (an immediate edge framing an opening toward a distant hillside is a
near-part / far-part pair with boundary evidence and a between-part in the surrounding range). The weights are a computational
choice; they are not calibrated probabilities. Because the near field is metrically unreliable (§2), the immediate range is
supervised by **ordinal and image-plane evidence only** (adjacency, height in the field, boundary jumps, "nearer than"), never by
metres; the surrounding range carries the metric supervision (10–30 m: median abs-rel ≤ 0.10, δ1 ≥ 0.78); the distant range is
represented (content, framing, sky / relief / skyline cells) with depth as order-only beyond 100 m and rough between 45 and
100 m. **Sensitivities** (§8): continuous depth alone vs depth plus ranges; centres at (1.5, 20), (2, 30), (3, 45) m; widths
×1.25 vs ×1.5. Vehicle-mounted panoramas (Apple, Mapillary pano) keep a provider flag so the immediate range of a car is not
read as a pedestrian's personal space.

## 6. Recurring patterns while preserving particularity

**Candidates considered.** (a) A learned dictionary of K relational patterns with a sparse non-negative mixture per
observation (chosen); (b) vector quantisation of the image latent (rejected as primary: forces one code per scene and collapses
variation); (c) post-hoc clustering of latents (kept as an *evaluation* of (a), not a mechanism); (d) graph-motif counting over
the qualified relations (kept as an interpretable baseline: motif frequencies over role × range × relation triples).

**Chosen mechanism.** Pattern p is a learned prototype over the *relational summary* of a scene: a fixed-size tensor of
content-role mass by range (5 roles × 4 ranges), pairwise relation strengths by range pair (adjacency, nearer, occludes,
framing / betweenness: 4 relations × 10 range pairs), and the pattern's own latent. An observation's expression vector is the
sparse non-negative code that best reconstructs its relational summary from the prototypes (a fold-fitted dictionary, non-negative
with an entropy penalty so several patterns can be active, and a required *remainder* term so no scene is forced into the
dictionary). The residual latent (§1) is the observation's cell / part latents projected orthogonally to the pattern
reconstruction and must itself reconstruct the withheld evidence together with the pattern term: the pattern objective therefore
cannot collapse distinct arrangements without paying in reconstruction.

**Guards.** Patterns are fitted only on training folds; near-duplicate frames of one capture count once (capture-balanced
weights); provider, camera-convention and missingness variables are regressed out of the relational summary before fitting, and
a pattern whose expression is explained by provider or missingness above a registered share is flagged, not deleted; rare
arrangements are representable through the remainder and the residual; K is swept (§10) and the retained-information curve is
reported rather than a chosen K. Prevalence of a pattern is reported as a count with support; it carries no valuation.

**Use.** Retrieval and comparison work on three levels: pattern expression (which recurring arrangements a scene shares with
another), residual (how it deviates), and cell-level codes (where in the frame). "Similar arrangement in Zürich and in Biel" is
a statement about expression vectors and residual distances, with the locations reported beside them; it is never a claim of
identity.

## 7. Multiscale structure

1. **Cells / patches**: cell latents from the encoder; the patch labels and cell depths remain on disk for finer variants.
2. **Content-bearing regions and qualified relations**: part latents pooled from cells by the eight-part labels (a supervisory
   summary; any other partition of the cells can be pooled the same way), with the relation heads and the measured relation
   tables.
3. **View-dependent scene**: image latent + pattern expression + residual + the camera frame; a photograph is one observation.
4. **Corresponding evidence across captures (where supported)**: same Mapillary sequence adjacent frames, or otherwise
   independently established overlap; used only for the tests of §8 and, later, for a shared structural component with a
   view-specific part. Co-location alone never establishes correspondence.
5. **Areas**: sets of observation codes per adaptive cell / block with the aggregation adapter's three estimands, within-unit
   dispersion, support, capture and provider composition; a place is described by its distribution.

Shared foundation: one encoder, one pattern dictionary and one semantic space trained on the union of the two city substrates
(with city held out in the transfer tests of §8); independent per-city training is only an ablation.

## 8. Attention and language

*Attention.* The measured teacher attention (directed part-to-part means with head SD, CLS per head) is an auxiliary target:
head H_attention predicts the directed part-to-part weights of the masked parts from the rest of the scene. Its contribution is
tested separately (ablation: train without it; evaluation: does the code retain it). Teacher attention, student attention and
human gaze are three different things and are never equated.

*Language.* The reference-free aligned vectors (cell and part level) are inputs and reconstruction targets (scheme A); the
reference-dependent CSLS scores are never targets. Language access to the latent space is a linear probe from the image / part
latents to the aligned space, fitted after training on training folds; it gives words to a region without shaping the latent to
the vocabulary. Detail that the vocabulary describes poorly stays in the latent and in the atom reconstruction.

## 9. Leakage controls and partitions

Splits by place → capture (sequence id where derivable, else badge) → image; **city-scale folds use 500 m blocks** (Zürich 119,
Biel 677; 250 m as sensitivity), because 10-km folds do not exist inside a 5-km footprint; a provider held out where support
permits; the sequence-adjacent frames of one capture never straddle folds. All normalisers, range centres, pattern
dictionaries, probes and reference statistics fit on training folds only. Evaluation retrieval uses evidence outside the
optimised distance (cell-level depth structure from the store, aligned cell vectors, camera-location covariates, sequence
adjacency).

## 10. Benchmarks required before any run is called anything (no runtime or memory is claimed here)

Latent size d ∈ {64, 128, 256}; patterns K ∈ {16, 32, 64, 128} with the retained-information curve; masking rate ∈ {0.15,
0.3, 0.5} and scheme mixture; loss weights by uncertainty weighting vs fixed; range centres and widths (§5); encoder depth
{2, 4, 6} layers; batch of scenes; memory per batch and images per second on one card, measured on the Biel substrate first;
tokenisation at cells (64) vs patches (1,089); pooled vs set representation for areas. The first experiment (registration)
fixes the smallest configuration that still answers its questions and records every one of these as measured, not assumed.

## 11. Implemented, tested, proposed (status as of 2026-09-30 00:49)

- **Implemented and certified**: the scene-graph extractor, assembler (exploded and sparse formats), verifiers, the downstream
  instrument (features, controls, aggregation, representation tests, harness), the city substrate extraction (running: Zürich
  5 km + Biel 15 km, U ≤ 8).
- **Completed tests**: the gallery and pilot runs (RESULTS 2026-09-29), the assembler certification, the near-field depth check
  above, the city grouping audit above.
- **Proposed, not built**: everything in §3–§8 (encoder, masked-reconstruction heads, prior head, pattern dictionary, residual,
  attention head, language probe, range weights), the training loop, the transfer tests. Human validation `not_run`.

## Amendment 1 (2026-09-30 01:20; engineering findings from the model battery, before any real-data run)

Two architecture decisions were forced by the planted-synthetic battery (`graph_pipeline/attention_lane/place_model/tests_place_model.py`):

1. **Token fusion must be nonlinear.** With an additive token embedding (content + position + geometry) and mean-style pooling,
   the image latent was almost invariant to a within-image permutation of which content sits where (0.06 of the inter-image
   distance): the pairing of content with position was pooled away before the encoder could act on it. Each token is now
   `fuse([content, position, geometry])` with a two-layer MLP after the placeholders are substituted, so the pairing lives inside
   every token latent (permutation moved the latent to 0.4–0.6 of the inter-image distance after the change).
2. **Token heads read the scene latent.** With heads on the token latent alone, withheld depth was recovered no better than the
   content-only prior (the per-image depth slope was readable from the image latent but not used by the token head). Every
   token head now reads `[token latent, image latent]`; withheld-depth error then fell from 0.56 (prior) to 0.45 on the planted
   set. The composition-only control is enforced inside the model (positions and geometry withheld on every token at every
   forward), so its arrangement sensitivity is exactly zero by construction.

The battery (6 checks, CPU, synthetic tokens) now certifies: withheld groups cannot leak through the masked tokens; token-order
invariance; prior mode is arrangement-blind; relation labels are never inputs; a planted per-image depth slope is readable from
the latent (R² 0.15–0.25 at d = 32) and not from the composition-only control or a null set; withheld depth is recovered better
than the prior. What the synthetic cannot certify: exact-position recovery (its content fixes only the row band), real-data
recurrence, transfer. Runtime measured on CPU for the pilot cache: 1.6 M parameters at d = 64, about 1.5 s per epoch per 800
images on four threads; nothing is claimed for the city scale until measured there.
