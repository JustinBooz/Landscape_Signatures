# External landscape reference-dataset acquisition manifest

**Compiled 2026-09-27.** Data-acquisition and documentation only — no statistical test was run and no part of the
visual/embedding instrument was touched. Scope: the 10 external reference datasets needed to compare this
project's visual landscape axes, image communities and geographic regions against established Swiss
landscape references. Method: one independent research pass per reference (web search + document fetch +
attempted download), each followed by an independent adversarial verification pass that re-opened every kept
file, recomputed every checksum, re-hit every URL, and checked for fabrication, access-control bypass, and
silent dataset substitution. Two prompt-injection attempts embedded in fetched web pages were detected and
ignored (§7, §10 below) — flagged here for transparency, no action was taken on either.

All downloads live under `geodata/reference_typologies/<slug>/` (gitignored, 488 MB total, sha256 recorded for
every binary). Nothing under `graph_pipeline/`, `webapp/`, `config/`, any pre-existing `geodata/` subdirectory,
or any `v2/*.md` file was modified. `geodata/WSL_Zug/9_LT_POLY.gpkg` and `9_LT_MAP.gpkg` were verified
byte-for-byte untouched throughout (all 10 checks); no Vaud/Graubünden data was pulled from the WSL Shiny apps.

Where the independent verification pass found an error, the correction is applied below and the original
research finding is not reproduced uncorrected.

---

## 1. Swiss Landscape Concept (Landschaftskonzept Schweiz, LKS), FOEN/ARE 2020

| | |
|---|---|
| Provider | BAFU, with ARE, BAK, ASTRA as formal co-authors |
| Status | **Downloaded** — 6 PDFs, `geodata/reference_typologies/swiss_landscape_concept_2020/` |
| Coverage / date | All of Switzerland; adopted by the Federal Council 27 May 2020, updating the original LKS of 19 Dec 1997 (same Art. 13 RPG legal instrument, not a new one) |
| License | © BAFU 2020, standard federal-publication terms, no explicit open-data license |

**Finding: this is a text-only policy instrument, not a mapped product.** Full-text search of both the
52-page main report and the 51-page explanatory report confirms zero occurrences of "Karte" (map) tied to
the LKS itself — no coordinates, scale bars, polygons or GIS references anywhere. It sets 14 binding,
nationwide *Landschaftsqualitätsziele 2040* (7 general + 7 for named landscape-type categories: urban,
periurban, rural, high-alpine, agricultural, tourism-shaped, outstanding) plus sub-objectives for 13 federal
policy sectors — these are policy categories, not a spatial partition of Swiss territory.

Downloaded: German main report, official English translation, explanatory report (Erläuterungsbericht),
bilingual DE/FR illustrated summary, the 2024–2030 measures plan, and an implementation-status report.

**Gaps:**
- The full French/Italian main-report PDFs and the 1997 predecessor (Teil I/II) sit only on a broken BAFU
  legacy path (HTTP 502 site-wide since a Sept-2025 backend migration) — not retrieved. Whether the 1997
  version carried more explicit spatial content than 2020 is therefore an **open, unverified question**, not
  answered by inference.
- A draft (unsent) request to BAFU for the 1997 documents and current FR/IT links is included in §11.

Do not conflate this with **reference #2 (STL)** below — a genuinely mapped, unrelated ARE/BAFU/BFS product.

---

## 2. Landscape Typology of Switzerland (STL), ARE/BAFU/BFS 2011

| | |
|---|---|
| Provider | ARE (lead), BAFU, BFS |
| Status | Main typology + 3 special-evaluation layers **already held**; methodology/legend now **downloaded** |
| Coverage / date | National, STAND 31.08.2010, published 06.2011; **no newer edition exists** (confirmed against the live geo.admin.ch STAC record) |
| CRS | Held locally in EPSG:21781 (LV03); current official distribution is EPSG:2056 (not pulled — no reprojection, no re-download of what's already held) |
| License | Swiss OGD "OPEN-BY" — open use, cite source |

Already held: `geodata/STL/landschaftstypologie_extracted/Shape/Landschaftstypologie_Schweiz.shp` (456
features, `TYP_NR` 1–39) plus 3 special-evaluation shapefiles (touristic areas, near-natural areas, lake
landscapes; the extracted filenames have a mojibake in "Landschaftsräume" — cosmetic only, left as-is).
Confirmed via the live geo.admin.ch STAC item (`ch.are.landschaftstypen`) as the genuine official product.

**The gap this closed:** `TYP_NR` had no legend anywhere in the repo. Downloaded and verified: Teil 1
(methodology + Annex A1, the special-evaluations' exact selection rules) and Teil 2 (full prose description
of all 38 types) plus the public 1:600,000 overview map. **`TYP_NR` 39 = "Seefläche" (lake surface), a
residual fill class — NOT one of the 38 official named types** (the 3 special-evaluation layers cover lakes
thematically instead). Anyone consuming `stl_typology`/`TYP_NR` downstream should treat 39 as residual, not
a 39th type.

**Gap:** the three special-evaluation layers have no standalone geo.admin.ch catalogue entry of their own —
their only documentation is Annex A1 of Teil 1 (which is sufficient methodologically, just not independently
versioned).

---

## 3. Agroscope agricultural landscape types (Szerencsits et al. 2009)

| | |
|---|---|
| Provider | Agroscope (Agroscope Reckenholz-Tänikon ART) |
| Status | **Downloaded** — `geodata/reference_typologies/agroscope_agri_landscape_types/` |
| Coverage / date | National, 715 polygons, dataset dated 2010-01 |
| CRS | EPSG:21781 (LV03), as supplied |
| License | Citation-only condition: cite Szerencsits, Schüpbach, Conradin, Grünig, Walter (2009), *Agrarlandschaftstypen der Schweiz*, ART-Berichte Nr. 712 |

Agroscope's live `/dam/` file backend was returning HTTP 502 on every attempt (confirmed as a genuine
outage, not access-specific); all files were instead pulled from Internet Archive Wayback captures of the
same official URLs and verified byte-identical on a fresh re-fetch. Downloaded: the typology shapefile
(`AgrLTyp.shp`, single free-text field `Landschaft`, 55 distinct type names — no numeric code field, French
names live only in an ArcGIS `.lyr`), the Grundlagenanalyse input-layer bundle (11 shapefiles), the A3 map
poster (colour legend for all 55 types), and the 25-page methodology report.

**Not confused with:** the differently-authored, broader "Landschaftstypologie Schweiz" listing on
opendata.swiss — deliberately not downloaded here to avoid substituting a different product.

**Gap:** the full ART-Bericht 712 narrative text itself (as opposed to the map legend + methodology-only
PDF) exists only as a ResearchGate "Request PDF" record — not fetched (no login/paywall bypass). Draft
request in §11.

---

## 4. Biogeographic regions and OPAL subregions of Switzerland (Walter et al. 2013)

**Central finding — corrects the task's own framing:** OPAL subregions are **not** a finer tier of the
BAFU/Gonseth biogeographic regions. They are two separate, independently built Swiss regionalizations that
share intellectual ancestry (1990s CSCF species-similarity work) but not boundaries, codes, or region counts:

| | BAFU/Gonseth biogeographic regions | OPAL (Walter et al. 2013) |
|---|---|---|
| Levels | 6 regions / 12 Unterregionen | 5 Hauptregionen / 24 Subregionen |
| Basis | Species-distribution similarity (2001), boundaries **redrawn 2020** onto hydrological catchments | Same species similarity but **weighted by agricultural altitude zones**; explicitly stated in the report to diverge from Gonseth et al. 2001 |
| Codes | R1–R6 / U11…U62 | HRCode 1–5 / SRCode 1.1…5.3 |
| Status | **Downloaded**, standalone official (geo.admin.ch STAC, EPSG:2056) | **Downloaded**, both levels, real shapefiles (EPSG:21781) |

Full citation: Walter T., Eggenberg S., Gonseth Y., Fivaz F., Hedinger C., Hofer G., Klieber-Kühne A.,
Richner N., Schneider K., Szerencsits E., Wolf S. (2013). *Operationalisierung der Umweltziele Landwirtschaft:
Bereich Ziel- und Leitarten, Lebensräume (OPAL)*. ART-Schriftenreihe 18, Agroscope. **OPAL is fetched as an
actual vector shapefile in both levels**, not a rendered map — this is the specific gap the task asked to
close, and it is closed.

**Project-relevant gotcha:** this project's own `graph_pipeline/labes_joins.py` already embeds a bare
6-class extract (`biogeoregio_2018`, EPSG:21781, codes only, no name field) inside
`geodata/LABES/labes_36_zersiedlung/.../LABES_36_Zersiedlung_2018.gdb`. Its code/name scheme matches the
freshly downloaded 2020-vintage official file exactly (same 6 names, same 1–6 order), but the embedded copy
likely predates the 2020 hydrological-catchment boundary revision — **geometry is not guaranteed identical**,
only codes/names. A future join replacing the embedded copy should not assume boundary identity.

**Gap:** the original Gonseth et al. (2001) 48-page explanatory report was not independently downloaded (its
content is already reproduced inside the downloaded 2020 data-description PDF, so no informational gap
remains, only a missing literal historical copy).

---

## 5. Van Strien–Grêt-Regamey (2022) landscape typology

| | |
|---|---|
| Provider | ETH Zurich (PLUS group) / Elsevier, *Environmental Modelling & Software* 155, 105462 |
| Status | Paper + code **downloaded**; **the classified typology itself is unavailable** |
| License | Paper: CC BY 4.0. Code: MIT (Zenodo 10.5281/zenodo.17245001, mirroring GitHub) |

Downloaded and verified: the open-access paper, its Elsevier supplementary figures, and the authors' own
DCEC (Deep Convolutional Embedded Clustering) implementation. The paper describes a 45-class unsupervised
classification over a 10×10 m national grid from 6 input layers (Sentinel-2 band ratios, SwissALTI3D,
swissTLM3D-derived population density, WSL tree-species %).

**Correction to the original file inventory** (caught by verification): the supplementary `.docx` holds
**4** embedded images, not 3 — 1 JPEG (Fig. A1, the class map) + **3** PNGs (Fig. A2 split across 3
continuation pages, not "2 PNGs, one presumably the map"). This is a description error only; the file itself
is genuine and correctly checksummed.

**The core deliverable — the classified raster/polygon layer itself — could not be obtained through any
open channel.** It is absent from ETH Research Collection (no companion ResearchData item), EnviDat, Zenodo
(code-only) and GitHub; the authors' own prediction script hardcodes an output path on a local Windows
drive, confirming it was never pushed to a public location. The one existing figure (Fig. A1) is a flat
rendered image with no CRS or attribute table — **not counted as acquired analytical geodata**, kept only as
visual documentation. Two of the six input layers (BFS population density, WSL tree-species map) require
their own request to those agencies; not pursued as they are generic upstream layers, not this paper's own
output. **Request required** — draft in §11.

---

## 6. SL catalogue of characteristic cultural landscapes (Rodewald, Schwyzer & Liechti, 2014)

**Do not confuse with the project's existing "Rodewald indicator framework"** — the 31 Kaplan-style
landscape-QUALITY/perception indicators already registered in `config/legc_vocabulary.yaml` (coherence,
complexity, scale, openness, atmosphere, …). That is a different publication by the same lead author. This
reference is a landscape-**TYPOLOGY** catalogue (39 exemplar types across 7 "textures": rock, forest,
agricultural, water, settlement, infrastructure, heritage), not a quality-criteria vocabulary.

| | |
|---|---|
| Provider (catalogue) | Stiftung Landschaftsschutz Schweiz (SL-FP) |
| Status | Catalogue **downloaded**; independent mapped application **downloaded** |

Downloaded: *Katalog der charakteristischen Kulturlandschaften der Schweiz* (2014, 100 pp — descriptive/
photographic, no digitized boundaries in the catalogue itself, correctly not fabricated here), plus a
genuine **independent third-party GIS mapping** of the catalogue's typology: canton Fribourg's *Typologie
des paysages fribourgeois* (2015 SL-FP-aligned cantonal study; 185 polygons, 24 of the 39 national types
realized, EPSG:2056, open government data) with its 2015 methodology report.

Explicitly excluded (documented, not substituted): the unrelated ARE/BAFU/BFS "Landschaftstypologie
Schweiz" (reference #2) and the WSL "Landschaftscharaktertypologie" project (reference #10), which uses the
SL catalogue only as one input among several rather than mapping its 39 types 1:1.

**Gap:** no independently mapped GIS layer covers the SL catalogue's full national extent — only the
cantonal Fribourg application was found within scope/time.

*A prompt-injection attempt (fake "system-reminder" text trying to alter git-commit attribution) was
embedded in one fetched web page during this reference's research; it was recognized as untrusted page
content and ignored — no commits were made.*

---

## 7. Cantonal landscape concepts

Checked: Zug (priority) + the 8 cantons where this project already does city-scale work (ZH, BE, BS, GE,
VD, SG, AG, LU) — not exhaustive of all 26 cantons, since the project's own city-scale regionalization is
explicitly not tied to a fixed canton list (`v2/DECISIONS.md`, 2026-09-27: "Cities are inspection contexts,
not mandatory boundaries or predefined classes").

| Canton | Result | Vector? |
|---|---|---|
| **ZG** | Landschaftstypen Zug (13 types, 2018) — genuine concept | No (PDF map only) |
| **BE** | Kantonales Landschaftsentwicklungskonzept (KLEK), 2020 — 20 types | **Yes** — native GeoPackage, the only one found |
| **AG** | Charakteristische Landschaftstypen Kanton Aargau, 2022 | No |
| **SG** | Landschaftskonzept, 2025 — 18 types | No download (live geoportal viewer only, no export button) |
| **LU** | Strategie Landschaft, 2018 — 6 categories | No |
| **GE** | Conception cantonale du paysage, 2024 | N/A — see note below |
| **VD** | Base typology study, 2025 — 12 types (overarching concept still in progress) | Vector exists but sits behind a `viageo.ch` order flow — not retrieved |
| **BS** | **Genuine gap** — no canton-wide concept exists (only a Richtplan policy chapter) | — |
| **BL** | Genuine concept in development since 2020 — **every page returned HTTP 403** (bot-blocking, no bypass attempted) | Request drafted, §11 |
| **ZH** | Yielded only a landscape-**protection-object inventory** (category 2), confirmed genuinely distinct from a canton-wide concept — nothing downloaded | — |

Geneva's 2024 concept explicitly rejects type-class categorization in favour of 5 named "ensembles
paysagers" containing named "entités paysagères" — a mapped product, but methodologically not a repeatable
typology, flagged as such rather than forced into the same bucket as the others.

Bern (KLEK) is the strongest result: opened and verified directly as a GeoPackage (`geodb.klek_landtypk_vw`,
20 polygon features with bilingual names) plus a GeoParquet copy and 107 documentary viewpoint points.

---

## 8. Regional landscape-quality project typologies (FOAG/BLW + cantonal)

**Reverses the task's working hypothesis.** Sampled 10 Landschaftsqualitätsprojekte (LQ-Projekte) across
German-, French- and Italian-speaking Switzerland (ZH ×2, AG, GL, UR, BE ×2, VS, NE, TI, GE, BL/BS) — the
large majority **do** publish a genuine internal landscape-type/unit map with a legend inside the project
report, not merely a perimeter polygon. This is a structural consequence of the federal ordinance: LQ
measures include a "type-specific" category, which forces each project to delineate landscape units before
assigning type-specific measures. The typology basis varies: a canton-wide handbook (ZH), a shared
supra-cantonal system ("Zentralschweiz", 10 types across LU/UR/SZ/OW/NW/ZG), the national STL 38-type
system spatially localised (BE, confirmed the cleanest case, also **BL/BS** — see correction below), a
cantonal reference system (Neuchâtel's 10 "Régions Homogènes"), or a locally invented typology (Glarus, 5
types; Valais Binntal, named localities).

**Confirmed genuine exception, reported not papered over:** Ticino/Vallemaggia names 5 landscape units in
text and states they were transferred to a GIS, but **no map graphic appears anywhere in the published
report**, and the companion source deliverable was not located.

No project in the sample published its typology as standalone downloadable GIS vector/raster data — every
genuine typology map found is a raster figure embedded in a PDF. The clean perimeter-only comparator the
task asked for was found at the **national programme level** instead (BLW's all-projects overview graphic,
colour-coded by rollout year, zero internal differentiation), since no individual project in the sample was
purely perimeter-only.

**Correction applied from verification:** the original record omitted a 14th, already-downloaded file —
*Landschaftsqualitätsbeiträge Basel-Landschaft und Basel-Stadt* (2015-12-17, 77 pp, 6 Landschaftseinheiten
with per-unit maps) — from both its dataset list and `manifest.csv`. Verified genuine (live BLW URL, byte-
identical) and **added to `manifest.csv`** (now 14 rows). Total: **15 files** (14 PDFs + 1 JPEG), not 14.

---

## 9. LABES perceived landscape character (survey microdata + methodology)

**Mostly already held — this closed documented gaps rather than re-acquiring data.**

Already held and now fully catalogued: `LABES_Rep_2020.csv/.sav` (respondent-level, n=2090, summer 2020) and
`LABES_2011_Daten_aufbereitet_fuer_Vergleich_2020.csv/.sav` (n=2814, summer 2011, harmonised item subset),
plus 13 per-indicator `Auswertungsprotokoll` PDFs.

**The gap this closed:** reading the `.sav` files' embedded SPSS metadata (not just the prose PDFs) produced
a complete codebook — verbatim German question wording for all ~250 `f`-coded items, and the exact
construction formula for every named sub-indicator (e.g. `Indikator_Ortsbindung = MEAN(f1601, f1602, f1603,
f1604_U, f1605, f1606, f19005)` — corrected from an earlier paraphrase that expanded `f1604_U` into the
German word instead of the real column token). This is more precise than the prose reports themselves, which
do not print an f-code table.

**Sampling weights, positively identified:** 2020 — `gewicht1` (national), `gewicht2a` (+regional boost),
`gewicht2b` (+cantonal boost); 2011 — `weigh_kt`/`weig_prk`/`weig_tot` (cantons / parks-oversampling /
combined; the 2011 wave oversampled park-municipality residents).

**Municipality identifier, confirmed:** `Gemnr` (2020) / `Nr_BFS` (2011) = the official BFS Gemeinde-Nr,
cross-checked numerically against the amtliches Gemeindeverzeichnis.

**Gotcha for any future join:** a field literally named `Kanton` (2020 file) is a **red herring** —
constant at `29 = "Schweiz"` for all 2090 rows (a panel/quota placeholder, label "Kanton gemäss PLZ"). Use
`Kantonsnummer` for actual respondent geography, never `Kanton`.

Downloaded: BAFU & WSL (2017), *Wandel der Landschaft* (Umwelt-Zustand Nr. 1641) — BAFU's own canonical URL
returned HTTP 502 (broken CMS link), fetched instead from the federal regiosuisse.ch portal, verified
byte-for-byte as the same officially-numbered document. **Not obtained:** Wartmann, Hunziker & Kienast
(2021), WSL Berichte 103 — its only host (dora.lib4ri.ch) returned HTTP 403 to every low-volume automated
fetch, consistent with bot-protection rather than access restriction (the report is openly published; a
person clicking through in an ordinary browser would very likely succeed in two clicks). No request message
was drafted for it, since it isn't actually access-restricted.

Survey fielding is confirmed to season level only (Summer 2011, Summer 2020); exact date ranges were not
found and most likely sit in the blocked 2021 report.

---

## 10. WSL landscape-characterization prototype (Zug)

Documentation-only pass; the two already-held, preliminary, non-public Zug GeoPackages
(`geodata/WSL_Zug/9_LT_POLY.gpkg`, 127 features; `9_LT_MAP.gpkg`, 192 features; both EPSG:2056) were
verified byte-for-byte untouched throughout and were not re-downloaded, published, or extended to VD/GR.

**POLY vs. MAP, now independently confirmed:** POLY holds the rule-based system's individual, overlapping
landscape-type polygons and is the primary reference; MAP is a derived, single-label display map built by
applying a fixed 15-type display hierarchy wherever POLY types overlap ("types with lower numbered values
are placed under types with higher values") — an uncovered MAP location is **not** evidence that no type
applies at the POLY level. This mechanism, previously known only informally via an email excerpt in
`v2/DECISIONS.md`, is now cross-confirmed live from the LCT_ZG viewer's own legend.

Both Shiny apps named in the task (`LCT_ZG` "final exploration", `Report_ZG` "intermediate clustering") were
inspected control-by-control: **both are viewer-only, with no download or export control anywhere in their
UI**, and neither exposes a canton selector (Zug-only deployments), so there was nothing to avoid touching
for VD/GR. `Report_ZG`'s feature catalogue documents ~110 named input variables (agricultural land-use,
swisstopo TLM3D, ISOS/IVS heritage inventories, building-age register, terrain/vegetation rasters) feeding
the rule-based classifier.

**Not obtained:** the underlying report, *Eine neue Landschaftscharaktertypologie für die Schweiz* (WSL
Berichte 190, DORA item `wsl:43029`) — the DORA repository's item-detail page is currently broken **site-
wide** (reproduced on a second, unrelated item ID; a client-side GraphQL call never resolves), not an
access-control issue. A draft (unsent) request to the project lead is included in §11.

**Unresolved discrepancy, reported not adjudicated:** a WSL/BAFU press release and a Geomatik Schweiz trade
article both state Zug has "22" landscape types; both the held files and the live viewer document exactly
15. Left open.

*A second prompt-injection attempt (a fake instruction block embedded in a fetched `zh.ch` page, encountered
during reference #7's research, not #10) was likewise recognized as untrusted content and ignored.*

---

## 11. Consolidated status

### Ready to use now
- **STL 2011** (#2) — full methodology + legend now in hand alongside the already-held shapefiles.
- **Biogeographic regions (6/12)** and **OPAL (5/24)** (#4) — both downloaded as real vectors; **must be
  joined as two separate categorical layers, never as one hierarchy**.
- **Agroscope agricultural landscape types** (#3) — typology + inputs + legend, full vector.
- **Rodewald 2014 SL catalogue + Fribourg mapped application** (#6).
- **Cantonal concepts for ZG/BE/AG/SG/LU/GE/VD** (#7) — BE has native vector; the rest are PDF-documented
  typologies.
- **LQ-project typology maps** (#8), 15 example projects across 3 language regions + the national
  perimeter-only comparator.
- **LABES respondent microdata + full codebook** (#9) — already held, now fully documented, weights and
  municipality IDs identified.
- **WSL Zug POLY/MAP + confirmed hierarchy rule and input-variable catalogue** (#10).
- **Swiss Landscape Concept 2020** (#1) — confirmed as a policy text with no spatial component to compare
  against (a negative result worth having on record, not a gap).

### Needs clarification (no action taken, flagged for a person)
- Whether the 1997 LKS carried more explicit spatial content than 2020 (#1) — primary source unreachable.
- The BL landscape concept (#7) and dora.lib4ri.ch's WSL Berichte 190 (#10) are blocked by what looks like
  bot-protection, not real access control — likely resolvable by a person clicking through in an ordinary
  browser rather than by a request.
- The van Strien–Grêt-Regamey (2022) classified raster (#5) is genuinely unpublished; only a direct author
  request can close this.
- Zug's "15 vs. 22 landscape types" discrepancy (#10) is unresolved.

### Drafted, NOT sent (per instructions — a person should review before sending any of these)

1. **To BAFU** (bnl@bafu.admin.ch) — broken links for the 1997 LKS (Teil I/II) + current FR/IT main-report
   URLs. Full text: `geodata/reference_typologies/swiss_landscape_concept_2020/` research record.
2. **To Agroscope/ResearchGate** — full ART-Bericht 712 text (German/French).
3. **To Maarten J. van Strien (ETH Zurich, PLUS group)** — the 45-class DCEC classified raster/polygon
   output and any class legend beyond the paper's partial prose descriptions.
4. **To Kanton Basel-Landschaft** (Amt für Raumplanung) — current status/documents for the in-development
   Landschaftskonzeption BL, Phase 1.
5. **To WSL / DORA** (marcel.hunziker@wsl.ch or dora@lib4ri.ch) — WSL Berichte 190 access, given the
   site-wide DORA item-page fault.

Full message text for each is preserved in the corresponding reference's research record under
`geodata/reference_typologies/`.

### What must still be requested from providers if pursued further
Two of Van Strien & Grêt-Regamey's six input layers (BFS population density, WSL tree-species map, #5); the
Vaud vector typology layer sitting behind `viageo.ch`'s order flow (#7); Basel-Landschaft's in-development
concept (#7, pending the 403 being resolved).

---

*Full per-dataset provenance (URLs, checksums, exact license text, methodology excerpts) lives in each
reference's own research record under `geodata/reference_typologies/<slug>/` — this document is the
cross-reference index, not a replacement for those records.*
