# Per-atom landscape-evidence synthesis and corpus prioritization

Registered 2026-09-23 23:22 by the pipeline session (battery certified 23:26), before any computation on real data, under the user's ruling of
23:11 ("The highest priority goes to finishing the landscape signal isolation … Full speed ahead NOW"). It consumes
the finished, receipted evidence arms of `landscape_content_separation_design.md` and its 09-23 amendment; it does
not change any of them. It characterizes; it does not gate. No quantity here is a probability that an atom depicts
landscape, and no atom is removed from anything.

## Question

For every converged ViT-L region atom (dictionary `lattice8_vitl_m32768_k64_s0_conv`, atoms 0–32767): which of the
five evidence arms of the design (§1) speak for physical landscape content replicated across independent captures,
which speak for acquisition equipment, which for appearance, where is the atom unsupported, and how do the arms
combine — reported as separate quantities, relative standings and descriptive tiers whose rules are fixed here.
Then, for every corpus frame: how much of its regional response falls on atoms of each tier, so that photographs can
be prioritized by the clarity of their landscape signal for the downstream axes, regions and attention work.

## Inputs (all existing, per atom, sha-256-pinned in the run receipt)

- **Geographic replication (G):** `geographic_replication/all_atom_support/s{0..3}-c{1,3}-b0.parquet` (agreement,
  `endpoint_active_both`, `top_cell_incident_share`, `endpoint_mass_concentration_index`) and
  `geographic_replication/scores/s{0..3}-c{1,2,3}-b{0,1,2}.parquet` (agreement, `directed_pairs`) — the replicated
  between-place contrast across creator halves within seasons at 1–5, 5–20 and 20–80 km.
- **Word-free anchors (A):** `global_atom_landscape_20260923/anchors/atoms.parquet` (`stl_gain_given_source`,
  `source_gain_given_stl`, `stl_transfer_mean`, `place_repeatability_gap_fold{0,1,2}`, `supported_source_pairs_fold*`)
  and `anchors/diagnostic_review/different_provider_sensitivity.parquet`.
- **Global scan (S):** `global_atom_landscape_20260923/atoms.parquet` and `statistics.npz` (`frame_count`,
  `source_count[8]`, `position_mass[64]`, `peak_count[64]`, `adaptive_places_present`, dictionary nuisance flags).
- **Caption support (P):** `caption_evidence/all_atom_caption_support/support.parquet` (combined_mapillary scope:
  active images / sequences / creators).
- **Caption context (C):** `caption_evidence/all_atom_context/{gemma4,molmo2}__{mapillary_expansion,
  mapillary_sequence}/` blocks, read with the producer's `table_from_block` (mean response): all-term signed
  standardized associations `continuous_r` with support.
- **Caption transfer (T), when its production receipts exist:** `caption_evidence/creator_transfer/production/
  validation/*.parquet` — per nominated term the validation outcome states (same_sign / opposite_sign / zero /
  unsupported) on held-out creators.
- **Screen-fixedness (F), when its receipt exists:** `screen_fixedness/atoms.parquet`
  (`v2/atom_screen_fixedness_prereg.md`): same-peak-cell rate across consecutive frames of one actual capture
  sequence, real minus shuffled-pair null, by heading-change stratum.
- **Capture-term list:** `graph_pipeline/outputs_v2_7b/env_axes/capture_terms.txt` (67 words; the approved s38
  capture partition), used only as a badge, never to drop a term.

Arms T and F are optional inputs: a run records which were present. A run without them is a *preliminary
generation*; the final generation has both.

## Per-atom quantities (NaN = undefined, never zero)

- **Support:** `frames_present`, `adaptive_places_present`, `n_sources_present`, `source_entropy` (normalized
  Shannon entropy of the 8 source frame counts), caption `active_images / active_creators` (combined scope).
  An atom is *assessable* when `frames_present ≥ 100` and `adaptive_places_present ≥ 10`; others are reported with
  every quantity but carry the tier `insufficient support`.
- **G:** a season is *supported* at band 1–5 km when `endpoint_active_both ≥ 20` (c≥1 design). `geo_seasons_supported`
  (0–4), `geo_seasons_positive` (agreement > 0 among supported), `geo_agreement_median` (median agreement over
  supported seasons), `geo_agreement_c3_median` (same at c≥3 where defined), `geo_concentration` (median
  `top_cell_incident_share` over supported seasons), `geo_agreement_5_20km`, `geo_agreement_20_80km` (median over
  seasons with `directed_pairs ≥ 20`, c≥1). `geo_season_specific` = exactly one supported season positive while
  ≥ 2 others are supported and ≤ 0 (an appearance badge).
- **A:** `cross_source_transfer` = `stl_transfer_mean`; `place_repeatability` = median of the three fold gaps and
  `place_repeatability_folds_positive` (0–3, over defined folds); `provider_gap` = median of the different-provider
  gaps; `source_gain` = `source_gain_given_stl`; `stl_gain` = `stl_gain_given_source`.
- **S (screen position):** `bottom_rows_share` = share of `position_mass` in grid rows 6–7; `peak_entropy` =
  normalized entropy of `peak_count`; `top_row_share` = rows 0–1 (sky band, reported only).
- **C:** per family and route, the ten strongest positive and ten strongest negative terms by `continuous_r` among
  terms with `term_creators ≥ 3` and `term_images ≥ 5`, stored verbatim with `continuous_r`, `on_off_difference`
  and support; `capture_term_share_{family}` = share of that family's ten strongest positive terms (expansion
  route, the larger population) whose words include a capture-list word; `family_term_overlap` = Jaccard of the
  two families' positive top-ten sets (expansion route).
- **T:** `transfer_same_sign_share` = share of validation (row × role) outcomes with state same_sign among defined
  outcomes (same_sign, opposite_sign, zero), with `transfer_outcomes_n`; NaN if none.
- **F:** `screen_fixed_excess` = `same_peak_rate_real − same_peak_rate_null` in the heading-change ≥ 30° stratum when
  it has ≥ 100 pairs, else the all-pairs stratum with `screen_fixed_stratum = "all_pairs"`; `screen_cosine_excess`
  likewise for the mean mask cosine.

Relative standings: for each quantity, the percentile rank among assessable atoms with a defined value.

## Descriptive tiers (rules fixed here; every component stays visible)

Counts are computed only for assessable atoms, over arms whose inputs exist. Quartiles are of the assessable
dictionary itself (relative standing), stated in the run receipt.

**Landscape-consistent count L (0–5), one point each:**
1. `geo_seasons_positive ≥ 3` and `geo_agreement_median > 0` and `geo_concentration < 0.5` (a positive replicated
   contrast not driven by one hotspot);
2. `cross_source_transfer > 0` (the STL profile transfers to a source it was not fitted on);
3. `place_repeatability_folds_positive ≥ 2` (the same place photographed by different sources agrees beyond
   different places of the same STL);
4. `provider_gap > 0` (the same holds with all Mapillary routes counted as one provider);
5. `screen_fixed_excess` below the assessable median (the atom's peak does not stay put while the camera turns) —
   only when F is present.

**Capture-consistent count K (0–4), one point each:**
1. `screen_fixed_excess` in the top quartile — only when F is present;
2. `source_gain` in the top quartile and (`n_sources_present ≤ 2` or `source_entropy` in the bottom quartile);
3. `bottom_rows_share` in the top decile;
4. `capture_term_share ≥ 0.3` in both caption families.

**Tier:** `landscape-consistent` if L ≥ 3 and K ≤ 1; `capture-consistent` if K ≥ 2 and L ≤ 2; `mixed` if L ≥ 3 and
K ≥ 2; `weak or uncertain` otherwise; `insufficient support` as defined above. Badges reported beside the tier:
`hotspot-driven geography` (geo_concentration ≥ 0.5), `season-specific geography`, `single-provider` (n_sources ≤ 2),
`no caption support`, `screen-fixedness unmeasured`, `transfer unmeasured`. **Visibility and obstruction (design
arm iv) are not measured by any input; the tier cannot separate a persistent tunnel interior from a rig part, and
says so.** Appearance (arm iii) is covered only by the seasonal replication badge.

## Corpus prioritization (stage 2)

Over all 16,576,564 frames, reading `pooled_region_responses/parts/*.means.npz` (frame mean response over valid
regions), per frame: `landscape_mass`, `capture_mass`, `mixed_mass`, `total_mass` (sums of mean responses over the
atoms of each tier; assessable atoms only), the three strongest landscape-consistent atoms with their responses,
`valid_regions`, and `response_observed`. Per adaptive place: the frame-weighted means of the four masses and the
landscape share. Selection-shift accounting: the share of frames per source and per STL type in the top decile of
`landscape_share = landscape_mass / total_mass` against the population shares. This is a descriptive ranking for
review and for prioritizing photographs; it is not an allow-list, not a validated mask, and not a landscape
probability. Unsupported frames stay in the table with their status.

## Known-answer battery (synthetic; certified before real data)

Planted per-arm tables in the exact input schemas, with the rules applied to them:
(a) a dashboard atom correlated with STL (screen-fixed top quartile, source-bound, capture terms) → capture-consistent;
(b) genuine landscape confined to one provider (replicated geography, positive place repeatability, not screen-fixed,
transfer undefined) → not capture-consistent, L ≥ 3 without the transfer point;
(c) a mixed atom (strong geography and screen-fixed) → mixed;
(d) ubiquitous landscape (no geographic contrast, positive transfer, place repeatability and provider gap, not
screen-fixed) → landscape-consistent through the non-geographic arms;
(e) equipment shared across providers (screen-fixed, positive transfer, low source gain) → K ≥ 1 and never
landscape-consistent with K ≥ 2;
(f) hotspot-driven replication (agreement > 0 but one cell carries ≥ 50 % of the mass) → geography point withheld,
badge set;
(g) weather-like season-specific geography (one season positive, three supported and ≤ 0) → badge set, geography point
withheld;
(h) an unsupported atom (frames < 100) → insufficient support, every quantity defined or NaN as specified;
(i) missing arms T and F → the run is labelled preliminary and the F-dependent points are skipped without changing
the others;
(j) the stage-2 mass sums on a toy corpus equal a dense oracle, with unobserved frames kept distinct from zero.
A certified marker carries the code sha; `synthesize` and `index` refuse without it or on any input sha mismatch.

## Outputs

`graph_pipeline/outputs_v2_7b/landscape_content_separation_20260923/evidence_synthesis/`: `atoms.parquet` (one row
per atom: every quantity, standing, count, tier, badges, the caption terms verbatim), `summary.json` (tier counts,
quartile cut-offs, arms present, input identities), `certificate.json`, `complete.json`, `index.html` (one row per
atom, sortable, linking the global scan's photographs), and `corpus/` for stage 2 (`frames.npz` shards with receipts,
`places.parquet`, `selection_shift.json`, `complete.json`). Numbers enter RESULTS §3l with the arms-present label.
