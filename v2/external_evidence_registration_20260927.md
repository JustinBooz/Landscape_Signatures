# External evidence: spatial references against the visual instrument (registered 2026-09-27 17:26; user directive 17:11 in DECISIONS)

**Question.** How do the visual regions, communities and continuous directions of the 2026-09-27 release correspond
to independent landscape references; how much held-out visual variation does each reference explain and how well
does the visual profile predict it in held-out areas; do visual differences rise across reference boundaries; and
what reproducible visual structure remains within each reference category. References are convergent evidence, not
ground truth; every layer is tested separately at its own scale and coverage; related layers are not independent
confirmations.

## Layers (inventory 2026-09-27; all local; CRS confirmed; nothing digitized from PDFs)

| layer | source · date | CRS | coverage | categories | overlap | join | lineage / prior role in this project |
|---|---|---|---|---|---|---|---|
| stl_types | ARE/BAFU/BFS Landschaftstypologie 2011, stand 2010-08-31 (LV03 shapefile) | 21781 → 2056 | national | 38 types + lake fill (39) | tiles | spatial | **used in discovery**: STL contrasts nominated the first 188 review atoms and the STL-guided feature screen (RESULTS §3i–k); the exact directions, regions and communities were fit without labels |
| stl_naturraum | same file, NATURRAUM | 21781 | national | 5 | tiles | spatial | same file as stl_types (coarser level), not independent of it |
| agroscope_agri | Agroscope agricultural landscape types 2009 (package 201001) | 21781 | national | 55 named types | tiles | spatial | none |
| biogeo_6 / biogeo_12 | BAFU biogeographic regions, 2020-05-08 revision | 2056 | national | 6 / 12 | tiles | spatial | an older copy (LABES_36 gdb, 7 codes) served as the atlas covariate `biogreg_c6` and as a local-axes context family (characterization, never tuning); the two levels are one file |
| opal_main / opal_sub | OPAL / UZL regions, 2013-01-16 | 21781 | national | 5 / 24 | tiles | spatial | none; the two levels are one source |
| fribourg_types | Typologie des paysages fribourgeois (mapped application of the 2014 SL catalogue), 2015 | 2056 | canton FR | 24 of 39 | tiles | spatial | none; results only inside FR |
| klek_be | Bern KLEK 2020 (data 2026-01-08) | 2056 | canton BE | 20 | tiles ("fliessend" boundaries) | spatial | codes reuse STL type numbers (shared lineage with stl_types); results only inside BE |
| zug_poly | WSL landscape-character prototype, 2026-09-22 | 2056 | canton ZG | 15 | **overlapping** (area ratio 1.75), kept multi-hot | spatial | **preliminary, non-public**; internal sensitivity reference only |
| zug_map | display hierarchy of zug_poly, 2025-08-23 | 2056 | canton ZG | 15 | tiles after gap-filling | spatial | non-public; used only to assess sensitivity to gap-filling |
| LABES 2020 survey | BAFU LABES Bevölkerungsbefragung 2020 (SPSS/CSV, 2,090 respondents, 874 municipalities) | — | national by municipality | 20 landscape-character elements, f30001–f30020 (0/1 per respondent) | — | BFS Gemeinde-Nr (`Gemnr`) → 2018 municipality polygons (LABES_36 gdb) → images by municipality via `muni_key.parquet` | LABES **indicators** (36 municipal means, incl. the threshold-compressed neu17 list with biogeoregion fallback) were atlas covariates; the respondent-level items were never used and are analysed here as observed responses with weights and counts |

Not used: the three STL special overlays (touristic / near-natural / lake landscapes: single-membership overlays, no
categories to test), the 2011 LABES survey (no element items), cantons as a reference. Access gaps are listed at the end.

## Visual objects under test (from the release, unchanged by this work)

- Continuous directions: the 256 leading exact directions, √λ-weighted, as 1-km observed-cell means (release binning
  store, cells with ≥ 20 images; area unit) and per image (capture unit).
- Regions: the 1-km ladder on 256 directions (h ∈ {2, 5, 10, 20} km, K ∈ {5, 10, 20, 50}).
- Communities: exact-graph Leiden at resolutions 0.1 and 1.0 (floored at 100 images) where a per-image comparison is
  made.
- Local axes: the held-out accounting per context (biogeoregions and cantons already exist as families).

## Tests (code `scripts/one_off/external_evidence_tests.py`; battery 4 checks)

**Assignment.** Each layer is rasterized in EPSG:2056 at 100 m; every image and every 1-km cell centre receives a bitmask
of memberships (overlaps preserved) and a coverage bit; 1-km cells also carry the share of each category among their
100 sub-cells. Cells outside the layer's coverage are excluded from that layer's tests (canton layers → the canton).

**Spatial dependence.** All held-out statistics use 10-km geographic blocks in 5-fold block cross-validation; all
intervals are 5-km block bootstraps (200 replicates; 100 for the heavier statistics). Frames are never treated as
independent: the area unit is the 1-km observed cell, the capture unit weights cells by their image counts.

1. **Correspondence (Q1).** Adjusted mutual information and Cramér's V (interval) between our regions and the layer's
   primary category on 1-km cells, area- and capture-weighted; best-match purity per category; per-category z-profiles
   of the 256 directions (area and capture) with bootstrap intervals on the leading four.
2. **Held-out explained variation (Q2).** Category means (multi-hot least squares) fitted on training blocks predict the
   held-out cells' 256-d vectors: R² against (a) a spatially structured baseline (5-km Gaussian mean of training cells)
   and (b) both together; the reference's value is the increment beyond the spatial baseline. Reverse: nearest-centroid
   prediction of the category from the visual vector in held-out blocks (balanced accuracy, macro-F1, per-category
   recall) against a 16-neighbour spatial vote and chance.
3. **Boundary effects (Q3).** For 1-km cell pairs 0.9–2.1 km apart, the visual distance across a category boundary
   divided by the distance within one category at matched separation (interval; per category).
4. **Within-category structure (Q4).** The share of total variance inside each category after its mean; the top-8
   within-category principal directions of the cell vectors and their split-half reproducibility (10-km block parity,
   principal angles at k = 2, 4, 8); the number of our 5-km/K = 50 regions lying ≥ 80 % inside the category; the
   local-axes accounting where the category is an existing context family.

**Sweep (amendment, user 2026-09-27 17:40; mode `sweep`, driver `_run_external_evidence_sweep.sh`).** The correspondence
test runs over every region level that exists: the 1-km ladder at all 10 bandwidths (1–50 km) and every K 2–200 on 256 and on
1,024 directions; the support-adaptive national lattice (500 m) at every support level (30–10,000 images) and every K; and the
per-image graph partitions already prepared as local-axes contexts (Leiden 0.1 / 1.0, HDBSCAN leaf; floored at 100 images), with
NMI on all images, AMI on a 2 M-image sample and Cramér's V. For every layer the comparison at **K = number of categories** is
reported at every level (AMI area and capture, Cramér's V, per-category and per-region best-match purity, confusion table, maps),
beside the best level at that K and the best of any K. Cells: covered 1-km cells with ≥ 20 images (area) and the same cells
resampled by image counts (capture); 500-m cells covered by the layer with ≥ 1 image, image-weighted. The 16-level table of
`tests` stays as the interval-bearing subset (block-bootstrap intervals on Cramér's V).

**LABES 2020 (code `scripts/one_off/external_evidence_labes.py`).** Respondent-level element responses aggregated to
municipalities with the national weight `gewicht1`: weighted share per element, effective respondent count, and a
binomial standard error; municipalities carry their respondent counts and are analysed only as municipal summaries
(nothing is said about fine-scale perception). Municipal visual profiles (area: cells; capture: images) from the same
store. Tests: held-out ridge prediction of each element's share from the visual profile (10-km block folds, R² weighted
by respondent counts) against a spatial baseline (neighbouring municipalities' shares) and the reverse (element shares
predicting the visual profile); per-element intervals; support reported by respondent-count strata (≥ 1, ≥ 3, ≥ 5).

## Interpretation rules

Agreement is convergent evidence. STL and KLEK share lineage; biogeo_6/12 and opal_main/sub are levels of one source
each; LABES indicators and the biogeoregions were characterization covariates. No external label enters the caption
protocol (arm Ø) or any fitting of the directions, regions or communities. Effect sizes, intervals, spatial support,
category coverage and source composition are reported; no single agreement score and no p-values decide anything.

## Computational choices (purpose · loss · consequence)

100-m rasterization (fast exact lookups; boundaries positioned to ±50 m; boundary tests use 1-km pairs so this is
negligible) · cells with ≥ 20 images (stable means; sparse ground excluded and reported) · 10-km blocks / 5-km
bootstrap blocks (dependence beyond 10 km is not removed; the spatial baseline shows what smoothness alone gives) ·
nearest-centroid classifier (the simplest predictor; a stronger one would raise the reverse accuracies) · categories
capped at 63 per layer (bitmask) · held-out statistics reported as unsupported below 20 10-km blocks (Zug: 8 blocks; the
joint fit diverges) · LABES ridge: features standardized on the training fold, strength from {10, 10², 10³, 10⁴, 10⁵} by inner
10-km block CV (2026-09-27 17:48: a fixed strength on the raw √λ-weighted scores, spread ≈ 10⁻⁴, collapsed every prediction
to the mean; replaced before any number was recorded); the survey file's decimal comma (17:39) · the layer chain runs
ungated (steps need < 2 GB; the gate's 300-s settle lock made each 12-s step cost five minutes).

## Access gaps (recorded separately; not pursued in this pass)

STL official 2056 GeoPackage (local copy is the 2011 LV03 shapefile); Agroscope ART-Bericht 712 full text; van Strien &
Grêt-Regamey 2022 classified layer; cantonal concepts ZG/AG/SG/LU/GE/VD (PDF or viewer only; VD vector by request;
BL 403; ZH inventory only; VS, SZ not investigated); SL catalogue 2014 national layer (none exists); LABES 2011 element
items (absent); Wartmann et al. 2021 (403); swissBOUNDARIES3D (absent; 2018 LABES_36 municipalities and BFS gg25 2025
boundaries are local; the 2020 survey's Gemnr refers to 2020 boundaries, joined to the 2018 layer with the mismatch
counted).
