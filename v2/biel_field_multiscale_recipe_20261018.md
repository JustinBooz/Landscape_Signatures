# Biel field: observed-territory multiscale extension — executable recipe (2026-10-18)

**Status: registered engineering recipe; implemented and certified on synthetic known answers and bounded real-row checks; the substantive
launch is NOT executed (left for review).** Objective (DECISIONS 2026-10-18, user): describe the observed 15 km Biel frame faithfully at
several scales, then establish which patterns persist across independent captures; whole-district extrapolation is an additional stress
test, never the sole gate, and its existing negative results stay in the record. Handoff: Codex, 2026-10-18 (acknowledged in
`v2_data/biel_field_multiscale_20261018/handoff_ack.json`). Configuration: `config/biel_field_ms_recipe_20261018.json`. Code:
`graph_pipeline/attention_lane/biel_field_ms/` (imports `biel_field` read-only; no campaign-2 file is edited). Numbers that come from
measurements are in the engineering report, not here.

## 1. Inputs and the fixed measurement space

- **Observations**: the 220,105 frozen train/validation rows of the certified campaign-2 code cache `prod_geo_detached` (payload digests
  verified on every load). The outer test (55,321 rows) is not in the cache and is never read.
- **Measurement space (fixed, independent of any fit)**: per row the teacher-derived 2 × 2 band configuration `y_bands` (band means of unit
  DINO.txt-aligned cell vectors over the row's 64 exterior cells, 4 × 1024: content *and* coarse within-image position, so a swap of contents
  between bands changes it), the image mean `y_img` (1024) and image-level atom presence (32,767-element bitset). These targets are
  byte-identical in both production caches: the measurement space does not depend on the adapter. Relation labels belong to a row's own
  parts and are not predictable from a location without that image; they are reported as out of scope for location-level laws (gap, §6).
- **Identities**: exact LV95 camera positions (camera positions, not object positions); capture = the bundle's recorded capture group (up to
  four headings at one position); provider; 500 m block; a **provider × capture-day campaign** joined from the images ledger through
  `observation_id` (bound sidecar). Recorded sequences exist for ~0.2 % of rows, so the campaign key is a *declared proxy* for a capture
  sequence / drive, not a verified sequence; unknown independence stays unknown.
- **Protocols** reproduce campaign 2 exactly (same folds, same capture-grouped 10 % stop rule, same seed; hashes checked): capture folds 0–4
  (complete held-out capture groups inside seen territory — the primary held-out test), region fold 3 (whole-district stress test), and a
  **descriptive** protocol (all training rows; in-sample description with a capture-disjoint stop slice).

## 2. Observation-based reference first (model-free)

Capture-weighted **empirical distributions of whole observed configurations** over neighbourhoods built from the protocol's FIT captures
only (a held-out capture never enters context, aggregates, banks, fit or stop statistics; in-sample queries exclude their own capture):

- **metric scales**: top-hat radii 12.5 m … 6.4 km (dyadic); **support scales**: the k nearest captures, k = 1 … 1024 (the scale adapts to
  sampling density; its metric radius is reported). All rungs are reported with their support; a neighbourhood with no capture is
  *undefined* (counted), never filled by a fallback.
- each capture carries total weight 1 split over its views (a 4-heading capture is one capture, not four); views are kept individually
  (headings are distinct configurations), so mixtures, rare members and content–arrangement dependence are retained;
- **restricted contexts**: captures of the query's own campaign removed (persistence across capture campaigns), or only other providers;
- **within-source coordinate reassignment**: capture positions permuted among captures of the same provider (each provider's sampling
  density preserved, the place–content link broken): what survives is a capture-density / source artefact;
- **cross-check**: with views averaged per capture (k = 16) the reference reproduces campaign 2's `nearest_captures_teacher` per row.

Scored by the energy score in the native space (exact for the empirical law; above 32 captures a capture-uniform subsample with the
U-statistic pair term). A **model-free ladder** on all training rows measures, per metric rung, the within-neighbourhood dispersion, the
change when the radius doubles and the contrast between adjacent neighbourhoods (unbiased energy distances, bounded subsamples): where
geographic variation lives across scales. Scale coverage is the full ladder; nothing is cut as insignificant.

## 3. Field stage (frozen visual encoder)

**Two learned fields, one primary.** The bounded real-row checks (engineering report) showed that a mixture over 4,096 atoms cannot
describe local distributions as finely as the observations themselves (held-out area-level energy distance at 50 m: 0.093 for the fit
captures snapped to atoms against 0.004 for the fit captures as observed). The **neighbour field** (§3a) therefore became the primary
learned field: it weights the actual nearest observations and has no quantisation floor. The atom field (§3b) is kept as the global
configuration vocabulary (distant analogues, word → geography maps, sparse areas) and as a comparator; its quantisation loss is reported.

### 3a. Neighbour field (primary)

- `p_θ(y | x) = Σ_j α_j(x) δ(y_j)` over the views of the **K = 32 nearest FIT captures** of x (the query's own capture excluded), with
  `α = softmax_j(s_θ(φ(x), φ(x_j), x_j − x, |x_j − x|, key(y_j)) + log w_j)`, w_j = 1 / views of j's capture. φ are the same dense
  multiresolution grids (3.75 km → 29.3 m); key is a learned 16-d projection of the neighbour's own fixed configuration. The scorer's last
  layer starts at zero, so the field **starts exactly as the k = 32 capture-weighted empirical reference** (tested to 1e-5) and must earn
  every change: location-dependent bandwidth, direction along streets, sharp boundaries (tested on a synthetic boundary) and content-aware
  weighting. Only camera positions and fixed teacher targets are read (no provider or campaign input). Every configuration it returns is a
  real photograph.
- Trained on the capture-weighted energy score of each fit capture's views against its neighbours (batches of 64 captures; a capture's
  views share one neighbourhood), stop rule on the capture-disjoint stop captures, cap 60 epochs, exact resume (tested on real rows).
  Neighbourhood distributions are not a separate training term here: a neighbourhood's predicted law is the mixture of its members'
  point laws by construction, and its fidelity is *evaluated* at every rung (§4); a node-level term over unions of neighbour sets would
  multiply the cost for an effect the bounded atom-field ablation did not show (observation-only ≥ with-term at equal epochs).
- Controls: `neighbour_reassigned` (within-provider coordinate reassignment) and the trained weighting applied to **other-campaign
  neighbours only** (persistence across capture campaigns).

### 3b. Atom field (global vocabulary and comparator)

- **Atoms**: M = 4,096 REAL fit rows chosen by capture-weighted k-means++ seeding in band space (D² sampling favours rare, distant
  configurations). Every atom keeps its full target panel and photograph. The quantisation loss (held-out distance to the nearest atom
  against the nearest other-capture fit row) is measured, not assumed.
- **Field**: `π_θ(x) = softmax(g(φ(x)))` over the atoms. `φ` = dense multiresolution grids over the footprint (cell sizes 3.75 km →
  29.3 m, bilinear, 4 features per level: coarse context plus local residual capacity; a cell no observation touches stays at zero), `g` a
  two-layer MLP. The output bias starts at the log capture-weighted atom marginal and the grids at zero, so the field *starts*
  geography-blind and must earn geographic structure. Sharp transitions are representable at the finest cell; distant analogues share atoms.
- **Objective**: capture-weighted energy score of `π(x_i)` against each fit observation with the atoms of its **own capture masked** (an
  observation cannot be explained by itself), plus λ = 1 × the energy distance between the field's aggregate over a neighbourhood's member
  positions and the members' empirical distribution, averaged over rungs 25 m … 3.2 km (overlapping lattice neighbourhoods, ≤ 16 nodes per
  rung and ≤ 16 captures per node per batch). A neighbourhood's predicted law *is* the capture-weighted mixture of its members' point
  laws, so coarse summaries are compatible with their constituent observations by construction (tested).
- **Training**: AdamW (grids lr 1e-2, MLP lr 1e-3, wd 1e-4), batch 1,024, early stopping on the capture-disjoint stop rows (energy score in
  the teacher space; patience 8, min-delta 1e-4), cap 60 epochs (a capped fit is reported as capped); exact resume from checkpoints.
- **Comparators** of the atom field (same atoms, loss and stop rule): `blind` (no location), `fourier` (the existing coordinate head's six Fourier
  wavelengths), `multires_obs` (no neighbourhood term), `multires_reassigned` (within-provider coordinate reassignment); the empirical
  reference at every rung; the existing campaign-2 coordinate heads on identical rows (their saved per-row scores).
- **Representation diagnostics**: `multires_zgeom_detached` / `multires_zgeom_control` train the same field with distances measured in the
  frozen visual codes z (detached adapter; frozen-v3 control) and are scored in the teacher space. Limited joint fine-tuning is proposed
  only if these comparisons show the visual representation is the bottleneck.

**Why this form (trade-offs).** Atoms that are real observations make every answer point at actual photographs, keep rare configurations
exactly, give presence and co-occurrence scores without factorisation, and make the learned field directly comparable with the empirical
reference (same atoms; only the weighting differs). The cost is discrete support: a configuration absent from the atom set cannot be
produced (the quantisation floor is measured). A generative output (continuous atoms in the 4,096-d space) or a z-space density decoded by
the frozen decoder were the alternatives: the first would create unobserved averaged configurations and lose the photograph link, the
second inherits the decoder's measured loss (campaign 2: decoding a row's own code scores worse than the raw nearest captures). Adding GPS or
more Fourier frequencies alone is not the advance: the new elements are neighbourhood-distribution supervision across scales, real-atom
laws and the persistence-centred evaluation.

## 4. Evaluation (descriptive fidelity and held-out persistence are separate outputs)

- **Per held-out row** (capture folds; the stop rows of the descriptive protocol): energy score on `y_bands` (joint configuration) and on
  `y_img`, presence and supported co-occurrence Brier (256 pairs chosen on the fit rows; campaign-2 pairs reused where the fit rows are
  identical), exchangeable ensemble ranks (calibration, 32 members), effective number of atoms. 95 % intervals by block bootstrap over
  500 m blocks with capture weights (as campaign 2). Paired differences on identical rows against the blind law, the Fourier field, the
  observation-only field, the empirical reference (every rung) and the existing coordinate heads.
- **Strata as columns** (never filters): provider; fit captures within 100 m; whether another campaign is within 100 m; rarity decile.
- **Estimator rules** (each found by a known-answer test during engineering and fixed before any reading): place-to-place energy distances
  are taken over pairs of **different captures** (the headings of one capture are dependent draws; in Biel they differ MORE than views of
  nearby captures, so view-level statistics would be biased); overlapping neighbourhoods are compared on
  **disjoint** capture sets (disk vs annulus to 2r; neighbour minus shared captures); a field's law at the held-out positions is compared
  with photographs of **other** held-out captures only (pairing a photograph with the law at its own position biases the distance
  downwards by ≈ (1 / captures) × the between-location dispersion); single-capture sides are undefined and counted.
- **Area level** (lattice neighbourhoods 50 m … 1.6 km with ≥ 2 held-out and ≥ 2 fit captures): unbiased energy distances between the
  held-out captures' empirical distribution and (a) the fit captures', (b) the field aggregate at the held-out positions, (c) the blind law;
  persistence share = 1 − mean ED(·, reference) / mean ED(·, blind). **Between-place contrasts**: node-pair energy distances from fit
  captures, held-out captures and the field (half nearest-neighbour pairs, half random), their rank correlation and the configuration
  variogram by separation. Genuine temporal change and viewpoint differences are not forced to agree: they lower these numbers and are
  reported, not removed.
- **Stress test**: region fold 3, same machinery, reported separately beside campaign 2's whole-district results.
- **Exposure**: the field reads only teacher targets and camera positions, so held-out captures are unseen by everything the field uses;
  the existing coordinate heads read codes of a production adapter that saw those captures (campaign-2 disclosure). The teacher itself is
  a pretrained frozen model.

## 5. Language and the connected interface

`place(e, n, radius | k)`, `word(term)`, `photo(row | vectors)` on an export of the descriptive fields: support (captures, providers,
campaigns, dates) → empirical neighbourhood configurations with member photographs → the neighbour field's learned weighting of the actual
nearest photographs → the atom field's aggregate law → measured DINO.txt terms
(whole image and per band) → unsupported variation (views poorly represented by any atom; mass outside the listed configurations).
Words are accepted only verbatim from the measured vocabulary (13,460 terms, sha-bound); scores are cosines in the inherited DINO.txt space.
This is **inherited language access**, not new conceptual learning: no invented names, no Commons-title admission, no new captioning.

## 6. Acceptance, gaps and claim limits

Certified before any substantive launch: synthetic known answers (multimodal places, sharp boundaries, coarse/fine aggregation, capture
imbalance, held-out exclusion, own-capture masking, shuffled/reassigned coordinates against a planted source-density artefact, score
definitions, reference cross-check, exact resume, immutability), bounded real-row runs of every stage, exact resume on real rows, atomic
exports with bound inputs. **Gaps reported, not dropped**: relation labels are row-specific and not scored for location-level laws;
verified sequence identities are absent (campaign proxy only); cross-capture correspondence is unestablished (8 pairs), so no invariance
claim. **Claim limits**: descriptive fidelity is in-sample; capture-fold persistence is persistence of patterns among recorded
captures of the same streets (adjacent frames of a drive are not independent; the other-campaign context separates this); geographic
predictability is association, not causation; a capped fit is not a converged one; no landscape type, meaning or human validity follows.
