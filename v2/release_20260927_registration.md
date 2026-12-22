# Release 2026-09-27: characterization and naming, regionalization to city scales, local explanatory axes (registered 2026-09-27 00:40; user directive 00:28 in DECISIONS)

One linked atlas over the finished exact-direction instrument. Everything below reuses the accepted
exterior mask v1, the exact spectrum (`v2/sparse_atom_axes_20260925.md`), the whole-corpus atlas
(`direction_atlas`, `direction_atlas_r1024`), the spatial-field regions
(`v2/spatial_field_regionalization_prereg_20260926.md`) and the registered caption protocol (arm Ø,
`config/prompt_ablation_preregistration.yaml`; Gemma-4-12B-it via vLLM, no user text). Computational
choices are listed at the end with purpose, loss and consequence; none is a scientific boundary.

## 1. Characterization and naming (Gemma-4, registered protocol)

**Language evidence.** Three admissible sources, kept in separate stores and never mixed with
unadmitted captions: (a) the existing admitted views (`targeted/exterior_v1_existing`: whole views
with all 64 cells E; 3×3 region crops whose clipped footprint is all E; 230,226 Gemma-4 records,
116,768 parents); (b) retained-only rectangle views of every eligible image the atlas or the regions
display (largest all-E rectangle of ≥ 8 cells inside the 518² frame; the `exterior_v1` rerun's 49,842
prepared rectangles first, then the release parents below); (c) **linked regional views**: for each
displayed photograph and each direction it illustrates, the clipped 3×3 window (194 px, the registered
region-crop geometry) centred on the retained cell with the strongest same-signed contribution to that
direction's image score; a window whose footprint is not all E is skipped and counted (diagnostic).
Views are captioned **whole** (`SERVE_LANE_PREPROCESS=whole`, recorded per record as
`preprocess`): the campaign's centre re-crop would have discarded the sides of wide rectangles; the
10,111 earlier `exterior_v1` records were captioned with the centre crop and stay as a separate
diagnostic. Release parents: the 61,323 decile photographs of the 1,024 directions (the 256-direction
set is a subset) and the 5,533 region photographs, 66,832 images, extracted from the corpus tars.

**Terms.** The certified extractor (`legc_caption_concept`, spaCy, verbatim lemmas and phrases) on
every record; terms are never rewritten. Excluded-content diagnostics (captions of unadmitted pixels)
are reported apart.

**Associations.** For a direction d: term presence in the rectangle captions of its top vs bottom
decile photographs (lift with a 95 % bootstrap interval over capture sequences; split-half by 5-km
block parity; per capture source), and in the window captions against the window's cell score. For
an atom: window captions where the window's cells carry the atom against windows where they do not.
Counterexamples are listed (top-decile photographs without the term, bottom-decile photographs with
it). **Names** are the measured terms verbatim, ranked by lift, shown with their interval, split-half
agreement and source spread; no term is accepted or rejected by a threshold, no prompt is used.
**Unstable directions** (split-half matched |cos| below the block's median) are read through their
reproducible block: directions are grouped into eigenvalue blocks whose split-half principal angles are
recorded (`full_exact/split_half.json`), and terms are associated with an image's block energy (share
of its token variance in the block) instead of the single direction.

## 2. Regionalization from national to city scales

**Support-adaptive fields.** Fine lattice of 100 m (LV95); summed-area tables of the image counts
and of the 256 direction-score sums; for every cell and every support level n ∈ {30, 100, 300, 1,000,
3,000, 10,000} images, the field is the mean over the smallest centred square window (100 m … 51.2 km,
powers of two) holding ≥ n images; the window size is stored as the local resolution map. The scale
ladder is therefore in images, not kilometres: in a city the 100-image window is a few hundred metres,
in the mountains several kilometres. Cells whose window had to exceed 6.4 km are marked unsupported at
that level; cells without photographs of their own are "smoothed-only". Direction weighting √λ as in
the registered instrument (unweighted as sensitivity).

**Regions.** Ward under 8-neighbour contiguity per support level: nationally on the 500-m lattice
(every K 2–200), and inside **inspection windows** on the 100-m lattice (every K 2–100). Windows are
the 12 densest 15 × 15 km support peaks of the corpus plus any window the user names; they are contexts
for inspection, not boundaries. Stability by block bootstrap (blocks 500 m in windows, 5 km nationally,
20 replicates), source-removal, source-reweighting and direction-weighting sensitivities as in §4,
boundary sharpness, profiles as z-scores.

**Links.** Every region page shows photographs from its interior and boundary band with the region's
strongest direction shaded on the retained cells (the atlas photograph instrument) and links to those
directions, to the photographs' rectangle and window captions, and to the atom contributions.

## 3. Local explanatory axes (deliverable 5, executable form of the 2026-09-26 design)

**Contexts** (families; tokens belong to one context within a family, families overlap): (G) spatial
regions at 5 km / K = 10 and 2 km / K = 20; cantons; biogeoregions; the inspection windows of §2; (V)
exact-graph communities of ≥ 10,000 images at resolutions 0.1 and 1.0, HDBSCAN leaf modes of ≥
10,000; (S) capture source × spatial region (5 km / K = 10). Each context is its images' retained
tokens, split into halves by 5-km block parity.

**Fit, directly on the tokens.** One GPU pass over the token archive accumulates, per context and
half, Z = XᵀX Ω with Ω = [V₂₅₆ | 128 Gaussian columns], Σ‖V₂₅₆ᵀx‖², n and Σx; two more passes run
subspace iteration on the residual (I − VVᵀ)C(I − VVᵀ) with V the global top-256; Rayleigh–Ritz gives
each context's leading 64 residual directions and eigenvalues. **Accounting per context:** global
coverage tr(VᵀCV)/tr(C) at R = 256 (and the exact value at any R from the stored scores); incremental
fraction of the context's own residual directions at ranks 1…64, fitted on half A and **evaluated on
half B** (held-out), and the reverse; the in-sample value beside it. Nothing is counted twice: the
residual is orthogonal to the global subspace by construction, and totals are never summed across
families. Explicit weighting: every token counts once; contexts are not re-weighted by size.

**Characterization and names.** The leading four held-out-supported residual directions per context
receive the atlas instrument restricted to the context (distribution, geography, covariates, atom
composition) and 30 decile photographs each with shaded retained cells; their names follow §1
(rectangle and window captions). Display budget: 4 directions × 30 photographs per context.

## 4. Interpretive weaknesses resolved

- **Sensitivities separated** in the regionalization: source removal (mean over the eight hold-outs),
  source re-weighting (equal sources) and direction weighting (unweighted vs √λ), per cell and per
  region; the √λ weighting is stated wherever fields are compared.
- **256 vs 1,024 directions:** per bandwidth and level, cells whose best-matched region differs
  between the two widths are mapped; boundaries that move are listed with their sharpness and support.
- **Observed vs smoothed:** cells with photographs are distinguished from smoothed-only cells in every
  map and every region table (share of observed cells); the adaptive instrument of §2 reports the local
  window size and marks unsupported cells.
- **Variance coverage vs reproducibility vs semantic support:** per direction block, three columns:
  cumulative variance fraction; split-half agreement (matched |cos|, subspace principal angles);
  number of terms with reproducible association (§1) and their strength. A direction is "characterized"
  only when the third column is non-empty; the first column never stands in for it.

## 5. The linked atlas

`graph_pipeline/outputs_v2_vitl_sparse_atom_gram_20260925/release_20260927/index.html`: global
directions (statistics, photographs with cell fields and atom contributions, terms and names, block
membership), regions at every scale (national ladder, inspection windows, sensitivities, observed
cells, photographs with captions), local axes per context (accounting curves, photographs, terms), and
the weaknesses table. Every photograph links to its rectangle and window captions and to its token
contributions. Increments are published as stages finish; each page states its stage of completeness.

## Computational choices (purpose · loss · consequence)

| choice | purpose | loss / privilege | consequence |
|---|---|---|---|
| 256 directions as field width | the tail changes no regional reading (sensitivity 2026-09-26) | tail variance (11 %) enters fields only via §1 blocks | regions stated for 256; 1,024 shown where boundaries move |
| 100-m lattice, power-of-two windows, n ∈ {30…10,000} | resolution follows support | window shape is square; levels are discrete | local resolution map published beside each field |
| 12 densest windows | inspect within-city structure | cities not among the 12 are not inspected (any window can be added) | windows are contexts, never classes |
| ≥ 10,000 images per visual context; 64 residual directions; 4 named | GPU memory and display budgets | small contexts and deep residual ranks are not characterized | accounting curves are reported to rank 64 regardless |
| Gemma-4 only (no Molmo-2 in this release) | one card, one protocol | second-model agreement not measured | records carry the model; a second family can be added under the same store rules |
| whole-view preprocessing for prepared views | caption the retained pixels, not their centre | breaks byte-comparability with the 10,111 centre-cropped records | those records stay a separate diagnostic |
| caption order: 256-direction decile photographs, region photographs, exterior_v1 rectangles, 1,024 tail | reviewable increments | later increments arrive later | each stage of the atlas states its caption coverage |
| phase-2 subset (user 12:19): leading 256 directions × deciles 1, 2, 9, 10 + region photographs of the 256-direction regionalization; phase 1 paused at 31,939 rectangles | wrap the session sooner | middle-decile windows and the 257–1,024 tail carry no caption evidence yet; the tail is read through blocks | the ledger keeps every view; a later run extends the same stores by uid-skip |

Code (all `scripts/one_off/`, checkpointed, resumable): `release_extract_images.py`,
`release_caption_views.py` (rectangles + linked windows), `_run_release_captions_p*.sh`,
`release_term_associations.py`, `spatial_field_regions_adaptive.py`, `local_axes_pass.py`,
`release_atlas.py`.
