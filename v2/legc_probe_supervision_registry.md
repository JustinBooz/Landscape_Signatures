# Leg C probe supervision registry — 31 Rodewald indicators (FOR USER REVIEW)

Drafted + adversarially verified 2026-08-05 (workflow wf_36c53359-00f: 3 inventory agents → mapper
→ 2 independent verifiers; every column name, dtype, coverage and n below was re-measured against
the on-disk parquets, not quoted from docs). **No fit runs until this registry is approved.**

**Rulings that bind (user):** targets are the 31 indicators strictly — no synthesized sub-terms,
no VLM labels; geodata/LABES enter as supervision TARGETS and residualisation CONTROLS only,
never probe inputs; the probe reads only the image embedding at inference.

**The key discovery of the verification pass:** the raw LABES survey
(`geodata/LABES/.../LABES_Rep_2020.csv`, 2,090 respondents / **874** municipalities keyed by BFS
number) carries **per-respondent columns the sidecar never exposed** — including separate
`Indikator_Kohärenz` / `Indikator_Komplexität` / `Indikator_Lesbarkeit` (the sidecar only has
their project-side average, ind27), plus `Indikator_Mysteriosität`, `Indikator_Vergangenheitsbezug`
and `Indikator_Eigenart`. These are BAFU-published indicator measurements — admissible under the
strict-31 ruling because they ARE the cited reference's measurements of individual indicators, not
invented terms. This upgrades four indicators from "no target / blended target" to direct route A.
⚠ Parsing trap (verifier's own retraction): the survey CSV uses **comma decimal separators**;
naive `pd.to_numeric` silently drops 25–70% of values. Always `.str.replace(',', '.')` first.

## Routes
**A** = LABES survey perception measurement (the indicator's own cited reference) ·
**B** = physical geodata/LABES weak target (construct gap stated) · **C** = human-coding study
(future) · **D** = registered geometry route (probes must NOT duplicate) · **NONE** = no
admissible supervision now.

## The registry

| Indicator | Route | Target | Real n / resolution | Notes |
|---|---|---|---|---|
| Landscape coherence | **A** | survey `Indikator_Kohärenz` | 874 munis (69 distinct means) | separate column, NOT blended ind27 (fix F1) |
| Complexity/diversity | **A** + D | survey `Indikator_Komplexität` | 874 munis (73) | geometry route (local spectrum) is separate + registered; probe = the *perceived* channel |
| Specific topography | B | `elevation_m`, `slope_deg` (+sin/cos aspect as control) | ~1.27M dedup dev frames | relief ≠ "shaping perception"; measurable shadow only |
| Nature-related elements | B | `labes_ind_neu14_ndvi_input_2020` (10 m), forest/water distances (log) | ~1.27M frames | strongest B route; `ind32_anlagefrei` REJECTED (98.2% one class after nodata) |
| Objective rarity | **D only** | — | — | = embedding extremity/localizability; a probe would duplicate the registered instrument |
| Scale | B (weak) | GWR nearest-building stats **gated ≤25 m** (sens. ≤50 m) | ~1.27M → 24.9% pass gate | ungated, the building isn't in the photo (median GWR distance 64 m) |
| Openness / Enclosure | B (weak) | `in_forest` (chosen over `ind1_wald` — they disagree 2×; polygon containment, 100% cov), `building_density_250m` | ~1.27M frames | plan-view proxies miss what the camera sees; honest ceiling. **CORRECTED (LEGC review D14): "forest densities" struck — no such column exists in v2 geodata (road/building densities only)** |
| Atmosphere/Ambience | NONE → C | — | — | definition: "cannot be identified by vision alone" |
| Environment | B (partial) | `labes_ind14_licht` (500 m VIIRS); road/rail distance as crude noise proxies | ≤12,488 light cells | light clause only; sound/smell/thermal unmeasured (per D4 label rule) |
| Beauty | **A** | `labes_ind24` / survey Schönheit | 874 munis (75); 221 with ≥3 respondents as robustness | the CSV's own cited reference measurement |
| Fascination | **A** | `labes_ind29` / survey | 874 munis (155) | direct |
| Mystery/discovery | **A** | survey `Indikator_Mysteriosität` | 874 munis (72) | fix F2 — previously believed unmeasured; direct Kaplan operationalization |
| Readability/legibility | **A** | survey `Indikator_Lesbarkeit` | 874 munis (127) | separate column (F1) |
| Safety and comfort | **NONE → C** | — | — | REJECTED as B (verifier R1): road proxies measure traffic only and already serve other rows; a number here would be read as "safety" |
| Appropriation/Publicness | NONE → C | — | — | social practice; nothing observes use/care |
| Distinctiveness | **A** + D | survey `Indikator_Eigenart` primary; `Besonderheit` robustness | 874 munis (80) | fix F4: Eigenart = character; Besonderheit drifts toward rarity (r=0.85, and 0.86 with continuity — report the correlation matrix) |
| Authenticity | **A** (perceived half of D2) | `labes_ind30` / survey Authentizität | 874 munis (139) | the localizability half waits on v2 s15; merge rule = open D2 sub-question |
| Cultural identity/meaning | NONE → C (+flag) | — | — | `Kultur_Heimat` survey item exists — **PENDING YOUR RULING** (below) |
| Locally adapted solutions | NONE → C | — | — | no observation of local adaptation; SAE atoms may later be classified here |
| Cultural heritage elements | B (weak) + flag | `nearest_building_year` gated ≤25 m, sentinels cleaned (year 1000, >2026) | ~60% cov before gate | `Kultur_Erbe` survey item is construct-closer — **PENDING YOUR RULING** |
| Place-referent continuity | **A** | survey `Indikator_Vergangenheitsbezug` | 874 munis (75) | fix F3; the sidecar's neu18 slug column REJECTED (project-invented compression, 40% one value) |
| Familiarity | NONE → C | — | — | personal knowledge; `ortsbindung` kept as correlate only, never the measure |
| Social inclusivity | NONE → C | — | — | — |
| Interactions/activity/vitality | NONE → C | — | — | REJECTED as A (F10): `neu16` is self-reported recreation frequency on unbalanced item baskets, not observable activity |
| Mixed uses/practices | future B | 250 m GWR use-mix entropy | — | requires a NEW spatial join (geodata work), not a column transform |
| Functional compatibility | NONE → C | — | — | — |
| Crossability/Permeability | B | `labes_ind9_zerschneidung` (log; 0→1,347 km² span) + **informative-missingness indicator** | ≤50,069 fragments | 40% null ⇔ camera inside a road barrier polygon — model, never impute (F8) |
| Accessibility to services | B | `labes_ind_neu2_abgeschiedenheit` (travel-time remoteness) | ~1.27M frames (366k distinct) | the one genuinely high-resolution access target; 17.6% exact-0 = in-settlement floor |
| Carrying capacity | **NONE → C** | — | — | REJECTED as B (R2): exceedance ratio whose denominator is measured nowhere |
| Participative governance | NONE → C | — | — | institutional |
| Institutional resource regime | NONE → C | — | — | institutional; manifest `license` is image copyright, unrelated |

**Score: 10 indicators route A · 8 route B · 13 NONE→human-coding (of which 2 flagged below).**
Multi-assignment collisions are declared (one column serving several indicators: neu2 → Nature +
Accessibility; densities → Environment + Openness + Scale) and the full 11×11 survey-target
correlation matrix (range 0.43–0.86) is published with any result.

## Design decisions (applied; flag if you disagree)

1. **Unit of analysis for route A: frame-level fits with the municipality label broadcast and
   municipality-grouped spatial CV** (874 groups; metrics reported at group level). The
   alternative — municipality-mean embeddings — would make the input unavailable for a single
   frame and stop the probe being an image probe (verifier F14).
2. **Fallback exclusion is exact, not heuristic:** rows whose `bfs_nummer` is not among the 874
   surveyed municipalities carry a biogeoregion mean, not a measurement — excluded. Enabled by
   `muni_key.parquet` (BFS number + biogeoregion per row, building now — the sjoin reuses the
   LABES enrichment's own context code verbatim). Out-of-CH rows (9.07%) dropped first.
3. **Residualisation is TARGET-side only** (source/type/month fixed effects on the label side).
   Residualising the embedding against location-derived nuisances would smuggle location into the
   input (verifier F13).
4. **Frame-level B population:** the registered dedup dev population (1,270,424 frames) —
   which **excludes mapillary_expansion entirely** (never phash-deduped). Expansion runs as a
   separate replication stratum with a coordinate-dedup caveat, not silently pooled.
5. **Reliability ceiling reported everywhere:** 52% of surveyed municipalities have exactly ONE
   respondent on a 1–5 scale; distinct municipality means run 69–155 per target. R² against these
   labels is bounded by label noise — the ≥3-respondent subset (221 munis) is the robustness cut.
6. **Reporting:** the joint Kohärenz/Komplexität/Lesbarkeit result carries their inter-correlations
   (0.56–0.65); no claim of clean separation.

## Survey items — APPROVED (user, 2026-08-05: "yes use them")

`Kultur_Erbe` supervises **Cultural heritage elements** and `Kultur_Heimat` supervises
**Cultural identity/meaning** (both route A, municipality means over the same 874 surveyed
municipalities). The `landschaftscharakter` element shares remain unused (not asked, not needed).
Registry status: **APPROVED — fits authorized.**

## Runnable now vs blocked

- **Now (CPU):** route-B frame-level probes (topography, nature, access, crossability, light,
  openness, scale) on the dedup dev population.
- **After `muni_key.parquet` lands (~today):** all 10 route-A survey probes.
- **Blocked:** Authenticity's localizability half (v2 s15, after kNN); route C (human-coding
  study); Mixed uses (new GWR join).
