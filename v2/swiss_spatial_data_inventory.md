# Swiss spatial-data inventory for the Rodewald indicator framework

**Compiled 2026-08-04** by merging six independent surveys (federal-statistical `F1`,
federal-spatial-planning/environment `F2`, cantonal `C`, municipal/city `M`,
crowd-commercial-mobility `X`, research-perception-longitudinal `R`) into one deduplicated
register. Indicator IDs are the registered Rodewald/Leg-C codes in
`config/legc_vocabulary.yaml` (31 indicators, ID_01–ID_31).

**Hard user constraint (2026-08-04):** any source that is LABES-derived, or that shares LABES's
definitional lineage, is **unusable as a proxy for an indicator whose definition traces to LABES
thinking**. Three severity levels are used throughout:

| flag | meaning | consequence |
|---|---|---|
| **RED** | the source *is* LABES, or is computed from LABES outputs | excluded outright as a proxy |
| **AMBER** | same institutional landscape-doctrine lineage (BAFU/ARE landscape policy, expert landscape-value judgment), or LABES's own *input* layer | usable only as a comparator, never as the primary proxy for a LABES-touched indicator; must be declared |
| **clean** | independent provenance and independent construct | usable |

A fourth, weaker category — **construct overlap** — is recorded where provenance is clean but the
*variable being measured* is the same thing LABES measures (e.g. OSM footpaths vs LABES ind35).
Those are usable but the overlap must be reported alongside the result.

---

## 1. Executive summary

**What was found.** 255 catalogued entries — **218 distinct datasets / data products** plus
**37 access portals and catalogues**. 25 entries had been reported by two or more surveyors, in
several cases under different names (§2.5 lists those; §2.4 resolves the substantive disagreements).

**Resolution.** **191 entries — 88% of the 218 datasets — resolve below the commune** — the level at which almost all
Swiss landscape research operates. Of these:

- **110 are at individual-object, building, parcel or per-image geometry** (trees, benches,
  luminaires, building solids, cadastral parcels, façade receptors, 6-DoF historical camera poses);
- **22 are fine rasters or point clouds between 10 cm and 25 m**;
- **30 are exact points with sparse sampling** (sensor stations, counters, POIs, dialect-survey
  localities);
- **10 are on the 100 m hectare grid**, 2 on the 100 m point lattice;
- **17 are sub-communal polygons** (USPAT1, city quarters, statistical zones, polling districts).

Only **16 entries are commune-level** and **11 are canton/region/national-aggregate only** — i.e.
the coarse tier that dominates published Swiss landscape work is 12% of what actually exists.

**Coverage.** **117 datasets are nationally complete**; **99 are partial** (single canton, a few
cantons, a handful of cities, or a rolling build-out); **2 are non-Swiss** reference sets used for
transfer learning or as comparators; 37 further entries are portals rather than datasets. The partial tier is not a consolation
prize: it contains the highest-resolution material in the country (per-bench cadastres, 50 cm
canopy models, a 20-year building-change history, per-polling-station voting), and the user has
asked for the finest data even where partial — so §4 treats fine-partial vs coarse-national as an
explicit design choice per indicator rather than a defect.

**Circularity.** **5 entries are RED and excluded outright** — the LABES indicator set itself, the
LABES/OPS population survey, the LABES 2 EnviDat release, the Kienast et al. 2020 visual-quality
survey (which is LABES 2011 under another name), and the WSL "characteristic landscapes" maps. Two
further sources (SchweizMobil and the cantonal Wanderweg layers), plus the Wanderweg sub-layer of
swissTLM3D, are **RED specifically for accessibility and recreation indicators**, because LABES ind35
is built from exactly them. **24 entries are AMBER** — chiefly the BAFU landscape-inventory family
(BLN, Moorlandschaften, Pärke), the ARE/BAFU/BFS landscape typology STL, ISOS as an expert-aesthetic
twin, the whole sonROAD18 modelled-noise family, the zoning layers (LABES neu_20/ind8 upstream), and
Arealstatistik as LABES's single heaviest *input*. Nine more carry **construct overlap** without
provenance contamination. Everything else — 180 of the 218 datasets — is clean.

### The 10 highest-value finds, ranked by (resolution × relevance to the 31 indicators)

1. **GWR/RegBL national bulk export, incl. the `gstat` building-status field** — building/address-point
   geometry, fully open with no registration, ~945 MB, **refreshed daily**. It is the finest federal
   geometry in Switzerland and the single broadest indicator payload here: `gbauj`/`gabbj` → ID_21,
   `gastw`/`garea`/volume → ID_06, `gkat`/`gklas` → ID_25 and ID_19, `strsp` → ID_18, and the status
   codes *Projektiert · Bewilligt · Im Bau · Abgebrochen* turn **ID_29 from a commune-level question
   into a ~10 m one**. Already partly held (`geodata/ch/`).
2. **STATPOP residence-duration and prior-residence variables at hectare, annual, national, open** —
   *Anwesenheitsdauer in der Gemeinde* (since birth / <1 / 1–5 / 6–10 / >10 y) and *Wohnort vor einem
   Jahr*. This **closes ID_22 familiarity**, which the project's own `v2/design_indicator_proxies.md`
   still lists as TODO with no identified source. Largest single gap-closure in the survey.
3. **The national 3-D stack: swissSURFACE3D LiDAR + Vegetationshöhenmodell NFI (1 m) + swissALTI3D
   (0.5 m)** — the only route to *measured* enclosure and human-relative scale rather than a proxy
   (ID_07, ID_06, ID_03, ID_02, ID_12), open, national, and with a genuine time dimension (VHM
   refreshes ~1/6 of the country every year, plus a historical VHM). Note: swissALTI3D is currently
   **not downloaded** — only a tile-URL list is held and `dem_cache/` is empty.
4. **Habitat Map of Switzerland v1.1 (WSL, 2024) — 1 m wall-to-wall TypoCH habitat raster** — a
   national ecological typology at *metre* resolution, distributed via EnviDat rather than
   geo.admin, so widely missed. Remote-sensing-derived, therefore causally clean for ID_04, ID_02
   and ID_05 exactly where LABES greenness/naturalness would not be.
5. **BFS "Dienstleistungen für die Bevölkerung – Erreichbarkeit"** — road-network distance from
   *every inhabited hectare* to the nearest facility in **35 service categories**, 2011/2015/2018/2021.
   A ready-made, national, open, hectare-resolution **ID_28** that most projects rebuild by hand from
   POIs, and it is causally clean (STATENT + ARE + swissTLM3D inputs only).
6. **The historical-image stack: Zeitreise (1844→, ~8,000 georeferenced sheets) + swisstopo LUBIS
   (1926→, per-image footprints, free since 2023/24) + Smapshot (>200,000 photos with full 6-DoF
   camera pose)** — together these convert **ID_21 place-referent continuity and ID_17 authenticity
   from proxies into measurements**. Smapshot's camera pose is the *same geometry* as the project's
   own street-level frames, which makes direct repeat-view comparison possible.
7. **swissNAMES3D — ~490,000 named objects as points, lines and polygons, with feature type and name
   language** — an off-the-shelf Lynchian landmark layer for **ID_13, ID_16, ID_18, ID_21**, native
   LV95, free, annual editions. Normally consumed as cartographic labels and essentially never as an
   indicator source.
8. **Zürich's object-level public-realm cadastres — Sitzbankkataster (every bench, with model type,
   CC0), Öffentliche Beleuchtung (every luminaire, with orientation angle, weekly), Baumhöhen 2022
   (50 cm LiDAR CHM, two epochs) — with OSM as the national coarse twin (105,158 benches, 70,395
   street lamps, 1,015,552 trees).** This is the only *physical measurement* of the Gehl-derived
   constructs **ID_15, ID_26, ID_14** anywhere in the survey; everything else at national scale is
   inference.
9. **STATENT hectare NOGA employment + the opentransportdata.swiss "Ist-Daten" archive** — the
   vitality/mixed-use pair for **ID_24 and ID_25**: a national annual hectare grid of establishments
   and FTE by 794 NOGA activities (Simpson index straight out of the box), plus *realised* (not
   scheduled) arrivals and departures per stop × trip × day, nationwide, free, multi-year. Almost
   everyone uses the GTFS timetable and never learns the actual-data archive exists.
10. **The LABES-free perception and governance evidence base** — because the RED exclusions remove
    every national landscape-perception survey, these become load-bearing: **Bevölkerungsbefragung
    Stadt Zürich** (CC0, Stadtquartier level, 1999–2025 biennial, 200+ attributes on safety,
    satisfaction, vitality, accessibility → ID_10, ID_14, ID_24, ID_28), the **Salak et al.**
    landscape-preference choice experiment (EnviDat, CC BY, 844 respondents → ID_10), and for
    governance the **Gemeindeschreiberbefragung / Nationales Gemeindemonitoring** (a full census of
    *all* ~2,100 municipalities across seven waves 1988–2023 — the only credible non-LABES source for
    **ID_30 and ID_31**) alongside BFS commune referendum turnout 1960→ and Swissvotes 1848→.

*Leading honourable mentions:* **Swiss-SEP** (a socio-economic index on overlapping neighbourhoods of
the 50 nearest households around *every* geocoded building in Switzerland — the finest social
geometry that exists for CH, restricted but obtainable, and it beats hectare STATPOP for ID_23);
Geneva's **CAD_BATIMENT_HISTO** (every geometric and attribute change to every building since Dec 2003);
Geneva's **cantonal isolated-tree inventory** (all non-forest trees, 29 attributes, base survey 1976,
weekly updates); **Basel's measured Leq sensor network** (the only noise data in this survey that is
not sonROAD-modelled, hence the clean falsifier for ID_09); Basel's **per-polling-station** ballot
results and its machine-readable **Vernehmlassungen** register (the closest thing to a direct
measurement of ID_30 in the country); and **Foursquare OS Places**, the only major POI set that is
Apache-2.0 and may therefore be permanently warehoused.
---

## 2. Full inventory

Sorted **finest-geometry-first**. Within each tier, entries are grouped by theme rather than
strictly ranked, because "finest" is not totally ordered (a 10 cm orthophoto and a surveyed bench
point are not comparable on one axis). Every coverage cell begins with `National`, `Partial` or
`Non-CH` so the tier counts in §1 are reproducible. `src` records which surveyor(s) reported the
entry; §2.4 resolves the disagreements.

### Tier 1 — Individual object, building, parcel, or per-image geometry

| # | dataset | provider | finest geometry | coverage | temporal | access | format + CRS | Rodewald indicator(s) | LABES risk | src | URL |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | Amtliche Vermessung (AV, DM.01-AV-CH) — parcels, building footprints, land cover, address points, E-GRID | cantons via geodienste.ch (KGK-CGC) | parcel polygon + building polygon + address point — the finest legal geometry in CH | National (free in AG, AI, AR, BE, BL, BS, FR, GE, GL, GR, SG, SH, SO, SZ, TG, TI, UR, VS, ZG, ZH + LI; **approval required: JU, LU, NE, NW, OW, VD**) | continuous, rolling snapshots | open download (20 cantons) / approval (6) | INTERLIS, GPKG, SHP, DXF, CSV, IFC; WMS/WFS/OGC API; EPSG:2056 | ID_31 (parcel fragmentation, **not** owner identity), ID_27, ID_06, ID_29 | clean | C | https://www.geodienste.ch/downloads/av |
| 2 | GWR / RegBL — Federal Register of Buildings & Dwellings, full bulk export | BFS | building centroid / building-entrance address point (EGID, EGAID, EWID, EGRID) | National (`ch.zip`) + per-canton files | **refreshed daily** (F1 verified `last-modified`) | **fully open, no registration**, ~945 MB ZIP, direct HTTPS | CSV in ZIP (GeoJSON via geo.admin layer); EPSG:2056 | ID_21 (`gbauj`/`gabbj`), ID_06 (`gastw`, `garea`, volume), ID_25 + ID_19 (`gkat`/`gklas`), ID_29, ID_18 (`strsp`) | clean | F1, F2, M | https://public.madd.bfs.admin.ch/ |
| 3 | GWR building-status / permit records (`gstat`) | BFS + cantonal/communal Bauämter | building level | National | continuous (daily) | open, inside the GWR export | CSV; EPSG:2056 | **ID_29** — status codes *Projektiert · Bewilligt · Im Bau · Bestehend · Abgebrochen* | clean | F1 | https://www.housing-stat.ch/de/help/42.html |
| 4 | ÖREB-Kataster (cadastre of public-law restrictions on landownership) | all 26 cantons; federal spec (swisstopo/cadastre.ch), many via OEREBlex | per-parcel legal extract + linked legal documents | National (federally mandated) | continuously maintained | viewer free everywhere; M2M web service per canton; **bulk vector varies by canton** | XML/PDF via M2M REST; underlying layers SHP/GPKG; EPSG:2056 | **ID_31 (closest available proxy)**, ID_29, ID_25 | AMBER where the restriction is zoning-based (LABES neu_20 upstream) | C | https://www.cadastre.ch/de/oereb-webservice |
| 5 | Grundbuch / registre foncier (ownership records) | cantonal land registries | per-parcel owner record | National | continuous | **RESTRICTED — not open data.** Owner name/type/acquisition date obtainable without proof of interest, but only as single-parcel enquiries; **no bulk extraction**; mortgage data needs demonstrated interest; ZH's online register has documented misuse problems | n/a | ID_31 (ownership) — **realistically blocked; use AV parcel fragmentation instead** | clean | C | https://www.cadastre.ch/de/grundbuch-schweiz |
| 6 | Nutzungsplanung kantonal/kommunal (MGDM 73.1 v1.2) — full zoning, not just building zones | cantons via geodienste.ch | parcel-level zone polygon (incl. agricultural, protection, special zones) | National (free: AG, AI, AR, BE, BL, BS, FR, GE, GR, JU, LU, NE, SG, SH, SO, SZ, TG, UR, VS, ZG; approval: NW, OW, VD; **not available: GL, TI**; ZH published separately) | rolling, municipality-by-municipality | open download / approval | INTERLIS, GPKG, SHP, WFS/WMS, OGC API; EPSG:2056 | ID_31, ID_25, ID_29, ID_26, ID_15 | AMBER — shared upstream of LABES neu_20 "Grundnutzungen" and ind8 "Bauen ausserhalb Bauzone" | F2, C | https://www.geodienste.ch/downloads/npl_nutzungsplanung |
| 7 | Bauzonen Schweiz (harmonisiert) | ARE + cantons (KGK-CGC) | zone polygons harmonised from cantonal plans, parcel-adjacent, metre precision | National (all cantons) | reference date 1.1.2022; 4-yearly cycle (2012/2017/2022) | open, free (Opendata BY, attribution) | GeoPackage; EPSG:2056 | ID_31, ID_29, ID_26, ID_25 | AMBER — LABES ind8 uses Bauzonen as input | F2 | https://www.kgk-cgc.ch/geodaten/geodaten-bauzonen-schweiz |
| 8 | Fruchtfolgeflächen (crop-rotation areas, MGDM 68.1) | ARE + cantons | parcel-level polygons | National, assembled from cantons (some lag) | irregular, cantonal cycles | free via KGK; also geodienste (per-canton terms) | SHP/GPKG/INTERLIS; EPSG:2056 | ID_31, ID_29, ID_26 | clean | F2, C | https://www.kgk-cgc.ch/geodaten/geodaten-fruchtfolgeflachen-schweiz |
| 9 | Landwirtschaftliche Nutzungsflächen (MGDM 153) — crop-type field parcels | cantons via geodienste.ch | **individual farmed field polygon with crop code** — the finest land-use layer in CH | National (free in ~18 cantons; registration: NE; **TI listed ambiguously free/registration — verify**; approval: NW, OW, VD; **not available: ZH, LI**; SG/UR only v2.0) | **annual** (direct-payment declaration year) | open / registration / approval | INTERLIS, GPKG, SHP, CSV, WFS/WMS; EPSG:2056 | ID_02, ID_04, ID_25, ID_17, ID_29 | AMBER — shared upstream of LABES neu_12 "Landwirtschaftliche Intensität" and ind2a "Nutzungsvielfalt" | C | https://www.geodienste.ch/downloads/lwb_nutzungsflaechen |
| 10 | Rebbaukataster (MGDM 151) — vineyard cadastre | cantons via geodienste.ch | vineyard parcel polygon | Partial — most wine cantons (per-canton matrix) | annual | open (status varies) | INTERLIS, GPKG, SHP, WFS/WMS; EPSG:2056 | ID_02, ID_04, ID_17, ID_19 | clean | C | https://www.geodienste.ch/services/lwb_rebbaukataster |
| 11 | Further harmonised geodienste themes: Bewirtschaftungseinheiten, Biodiversitätsförderflächen, Gefahrenkarten, Naturereigniskataster, planerischer Gewässerschutz, statische Waldgrenzen | cantons via geodienste.ch | polygon, mostly parcel/field level | Partial — per-theme, per-canton matrix | varies | mostly open; some approval | INTERLIS, GPKG, SHP, WFS/WMS; EPSG:2056 | ID_04, ID_29, ID_31, ID_14 | AMBER for Biodiversitätsförderflächen (LABES neu_12 upstream); others clean | C | https://www.geodienste.ch/services |
| 12 | swissBUILDINGS3D 3.0 | swisstopo | individual building solids with modelled roof shapes (LoD2) | National | rolling, tied to TLM | open (OGD, free) | FileGDB; EPSG:2056 | ID_06, ID_07, ID_01, ID_19 | clean | F2 (**HELD** `geodata/SWISSBUILDINGS3D_3_0.gdb`) | https://www.swisstopo.admin.ch/de/landschaftsmodelle |
| 13 | swissTLM3D — topographic landscape model | swisstopo | vector objects at ~1 m positional accuracy (roads, paths, water, land cover, single trees, walls) | National | annual edition | open (OGD, free) | GPKG/SHP; EPSG:2056 + LN02 | ID_27, ID_02, ID_04, ID_01 | clean **as a whole**, but two sub-layers are LABES inputs: the road/rail network feeds ind4, and the Wanderweg layer feeds ind35 (**RED for accessibility/recreation indicators — see rows 106–107**) | F2 (**HELD** `geodata/SWISSTLM3D_2026_LV95_LN02.gpkg`), X | https://www.swisstopo.admin.ch/de/landschaftsmodelle |
| 14 | swissNAMES3D — geographical names | swisstopo | >490,000 named objects as points, lines and polygons, with feature type and name language | National + FL | annual edition on a 3-year maintenance cycle (2026 edition current) | open (OGD, free) | GPKG/SHP/CSV + WMS/WMTS/REST; EPSG:2056 | **ID_13, ID_16, ID_18, ID_21**, ID_03 | clean | F2, X | https://www.swisstopo.admin.ch/de/landschaftsmodell-swissnames3d |
| 15 | ISOS — Bundesinventar der schützenswerten Ortsbilder | BAK (Federal Office of Culture) | site-level vector: Ortsbild perimeter + Gebiete / Baugruppen / Umgebungszonen polygons + Einzelelemente | **Partial** — vector geodata exist **only for records revised under the ISOS II method** (rolling); older ISOS I records are PDF-only | data status 1.5.2025; continuously revised | free via ISOS-Geoportal + BGDI/STAC; **STAC licence field reads "Proprietary"**; only the PDFs are legally binding. Confirm reuse with isos@bak.admin.ch | vector (MGDM); EPSG:2056 | **ID_20, ID_17, ID_16, ID_01, ID_19** | AMBER — not LABES (BAK lineage), but **an expert aesthetic/heritage judgment**, i.e. an expert-instrument twin for beauty/authenticity/coherence, not an independent measurement | F2 | https://www.bak.admin.ch/de/isos-geoportal |
| 16 | KGS — Kulturgüterschutzinventar (A / B objects) | BABS (with BAK, EKKGS, cantons) | object points (individual buildings/collections). A: 3,400; B: ~10,000 | National for A-objects; **B-objects held by cantons, not centrally published** | 2021 edition, periodic revision | A: open via geo.admin / opendata.swiss. **B: request per canton** | vector points; EPSG:2056 | ID_20, ID_18, ID_05 | clean (BABS civil protection, not BAFU landscape) | F2, X | https://opendata.swiss/de/dataset/kgs-inventar |
| 17 | IVS — Inventar historischer Verkehrswege, national | ASTRA / ViaStoria | line geometry with substance class per segment | National | continuous revision | open download (BGDI) | SHP/GPKG/INTERLIS; EPSG:2056 | ID_21, ID_20, ID_27 | clean | F2 | https://data.geo.admin.ch/ch.astra.ivs-nat/ |
| 18 | IVS — regional and local significance | ASTRA / cantons | line geometry, **much denser than the national set** | National (compiled per canton) | continuous | open download (BGDI) | SHP/GPKG; EPSG:2056 | ID_21, ID_27, ID_20 | clean | F2 | https://data.geo.admin.ch/ch.astra.ivs-reg_loc/ |
| 19 | OpenStreetMap Switzerland full extract | Geofabrik (OSM, ODbL) | individual object — node points, way lines, building polygons; no aggregation | National (CH + FL), **contributor-biased** (dense ZH/BS/BE, thin rural VS/GR/TI) | daily `-latest`; dated dailies; **yearly 1-Jan snapshots back to 2014**; minutely diffs | open, no registration; ODbL (share-alike) | `.osm.pbf` 541 MB / SHP / GPKG; EPSG:4326 | ID_02, ID_04, ID_24, ID_25, ID_26, ID_27, ID_28 | clean | X | https://download.geofabrik.de/europe/switzerland.html |
| 20 | ↳ OSM street-furniture / stay-quality layer (measured 2026-08-03) | OSM | point per object: `amenity=bench` **105,158**; `highway=street_lamp` **70,395**; `waste_basket` 30,047; `drinking_water` 14,866; `leisure=playground` 14,370; `fountain` 8,407; `picnic_table` 8,926; `tourism=picnic_site` 5,696; `shelter` 7,068; `toilets` 6,777 | National, contributor-biased | continuous | open | as above | **ID_14, ID_15, ID_26** | clean | X | https://taginfo.geofabrik.de/europe:switzerland/ |
| 21 | ↳ OSM pedestrian / trail network | OSM | line per segment: `footway` **428,932**, `path` **228,103**, `steps` **66,810**, `footway=sidewalk` 88,894; `route=hiking` relations 26,112; `sac_scale` 58,397; `trail_visibility` 22,027 | National | continuous | open | as above | ID_27, ID_28, ID_12 | clean provenance, **construct overlaps LABES ind35** — the provenance-clean substitute for SchweizMobil, but report the overlap | X | https://taginfo.geofabrik.de/europe:switzerland/ |
| 22 | ↳ OSM landmark / heritage / attention tags | OSM | point/polygon: `tourism=viewpoint` **4,500**; `artwork` 4,549; `historic=*` **17,333**; `attraction` 1,800; `heritage=*` 1,010; `wikidata=*` 54,175 (join key) | National | continuous | open | as above | ID_05, ID_11, ID_13, ID_16, ID_20 | clean | X | https://taginfo.geofabrik.de/europe:switzerland/ |
| 23 | ↳ OSM building-character attributes | OSM | building polygon: `building=*` >1.9 M; `building:levels` **164,942**; `start_date` 22,203; `roof:shape=gabled` 115,738; `addr:street` 2,085,957 | National | continuous | open | as above | ID_01, ID_06, ID_19, ID_21 | clean | X | https://taginfo.geofabrik.de/europe:switzerland/ |
| 24 | ↳ OSM `natural=tree` | OSM | **1,015,552 individually mapped tree points** | National (urban-skewed; `denotation=urban` 201,982) | continuous | open | as above | ID_04, ID_09 | clean | X | https://taginfo.geofabrik.de/europe:switzerland/ |
| 25 | Overture Maps — places + buildings | Overture Maps Foundation | POI point; building footprint polygon (>780 M global) | National (global) | monthly releases (latest 2026-06-17) | open — places CDLA-Permissive-2.0; buildings ODbL where OSM-derived | GeoParquet; EPSG:4326 | ID_25, ID_28; ID_01/ID_06 via footprints | clean | X | https://docs.overturemaps.org/attribution/ |
| 26 | Foursquare OS Places | Foursquare | POI point, ~100 M global, 22 attributes incl. category + `date_closed` | National (global; CH by bbox) | periodic releases | **open, Apache-2.0 — storable and redistributable**; S3 or HuggingFace | Parquet; EPSG:4326 | ID_24, ID_25, ID_28 | clean | X | https://opensource.foursquare.com/os-places/ |
| 27 | Zefix — Central Business Name Index (commercial register) | EHRA / Federal Office of the Commercial Register | registered domicile address per legal entity (geocodable to address point); legal form + status | National | **daily** | open REST API + XML dump + LINDAS SPARQL, free | JSON/XML/RDF; geocode → EPSG:2056 | ID_25, ID_24, **ID_31 (legal form / ownership type)** | clean | X | https://opendata.swiss/en/dataset/zefix-zentraler-firmenindex |
| 28 | Mapillary / KartaView street-level imagery | Mapillary (Meta) / KartaView (Grab) | per-image point + sequence line, sub-10 m spacing on covered roads | National (CH road coverage dense, off-road sparse) | continuous | free API token; CC-BY-SA both | JSON / vector tiles + JPEG; EPSG:4326 | the project's own image source; ID_02, ID_06, ID_07 | clean | X | https://kartaview.org/ |
| 29 | Flickr geotagged photos (API) / YFCC100M | Flickr / Multimedia Commons | per-photo GPS point with accuracy field | National (global; ~48.4 M geotagged in YFCC100M) | 2004–present (API); YFCC100M frozen 2014 | Flickr API key free (rate-limited); YFCC100M via AWS S3 | JSON / CSV+bz2; EPSG:4326 | ID_10, ID_11, ID_16, ID_24 | clean | X | https://multimediacommons.wordpress.com/yfcc100m-core-dataset/ |
| 30 | Wikimedia Commons geotagged images | Wikimedia | per-image coordinate | National (global) | continuous | open API (geosearch); per-file CC licences | JSON; EPSG:4326 | ID_10, ID_11, ID_16 | clean | X | https://commons.wikimedia.org/w/api.php |
| 31 | Wikidata Swiss geo-entities | Wikimedia | point per item; **73,749 items** with `country=Switzerland` + coordinate (measured 2026-08-04) | National | continuously edited; weekly dumps | open, CC0; SPARQL endpoint | JSON/RDF/SPARQL; EPSG:4326 | ID_05, ID_16, ID_18, ID_20 | clean | X | https://query.wikidata.org/ |
| 32 | Smapshot — the participative time machine | HEIG-VD (+ swisstopo, ETH, ZB, cantonal archives) | **6-DoF camera pose per historical photograph** (3D standpoint + roll/pitch/yaw + footprint) — the finest photo geometry in CH | National, **>200,000 images georeferenced** | photos ca. 1850–2000s; platform ongoing since 2016 | **open REST API**, open-source code; per-collection image rights vary | JSON API + image footprints; EPSG:4326 | **ID_20, ID_21, ID_17, ID_16** | clean | R | https://smapshot.heig-vd.ch/ |
| 33 | swisstopo LUBIS — scanned aerial + terrestrial photographs | swisstopo | per-image footprint polygon and flight-strip geometry; **terrestrial images have camera stations** | National | **1926–2010 analogue** + modern; continuously scanned | **open free download** since 2023/24 | GeoPackage metadata + TIFF/JPEG; EPSG:2056 | ID_21, ID_20, ID_29 | clean | R | https://www.swisstopo.admin.ch/en/application-lubis-viewer |
| 34 | ETH-Bibliothek Bildarchiv / E-Pics | ETH Zurich Library | image level; georeferencing partly via smapshot + ETHorama | National (3.5 M photos, large digitised subset) | ca. 1860–present | open API after free key; ~100k Public Domain + ~150k CC BY-SA | IIIF/REST, JPEG + metadata; EPSG:4326 where georeferenced | ID_20, ID_21 | clean | R | https://ba.e-pics.ethz.ch/ |
| 35 | Bilder der Schweiz Online (BSO) | SARI / UZH + ZB Zürich, NB, Fehlmann Foundation | georeferenced views via smapshot 3D camera pose | National (topographic art + photography) | ca. 1700–1950 | open portal + semantic endpoint; per-item rights vary | LOD/IIIF; EPSG:4326 | ID_20, ID_21, ID_17 | clean | R | https://bilder-der-schweiz.online/ |
| 36 | notreHistoire.ch | FONSART / RTS | user-supplied geolocation per image (point) | **Partial — Romandie only** | 19th c. – present | open platform + lab experiments; **API/bulk terms not confirmed** | web/JSON; EPSG:4326 | ID_20, ID_21, ID_18 | clean | R | https://notrehistoire.ch/ |
| 37 | Global Streetscapes | NUS Urban Analytics Lab | per-image point (Mapillary + KartaView) with perception scores 0–10 (safe, lively, beautiful, wealthy, boring, depressing) | **Partial** — 688 cities worldwide; **Swiss city inclusion NOT verified** | images ~2010s–2023; static release 2024 | open on HuggingFace | CSV/parquet + image IDs; EPSG:4326 | ID_10, ID_14, ID_24 | clean | R | https://huggingface.co/datasets/NUS-UAL/global-streetscapes |
| 38 | Place Pulse 2.0 | MIT Media Lab | per-image point; 110,988 GSV images, 1.17 M pairwise comparisons | **Non-CH** — 56 cities, **no Swiss city confirmed** | 2013–2016 | open (Dropbox); licence not stated | image set + comparison table; EPSG:4326 | ID_10, ID_14 (transfer only) | clean | R | https://centerforcollectivelearning.org/urbanperception |
| 39 | Scenic-Or-Not | Data Science Lab / Geograph UK | geotagged photo points, ~215–217k images, crowd ratings 1–10 | **Non-CH — Great Britain only** (the reference training set for a Swiss transfer model) | ratings collected 2012– | open download | CSV + image URLs; EPSG:4326 | ID_10 (training label source) | clean | R | http://scenicornot.datasciencelab.co.uk/ |
| 40 | Inside Airbnb | Inside Airbnb (scraped) | listing point, jittered ~150 m; + calendar + review dates | **Partial CH only: Geneva city (2026-06-29) and canton Vaud (2026-06-15)** | quarterly snapshots, multi-year archive | open CSV download | CSV.gz; EPSG:4326 | ID_29, ID_25, ID_24 | clean | X | https://insideairbnb.com/get-the-data/ |
| 41 | Shared mobility (GBFS) — bikes, e-bikes, scooters, cars | SFOE / sharedmobility.ch | individual vehicle or station coordinate, real time | National (all participating providers) | real time; **no published history — must self-archive** | open, no key | GBFS 2.1/2.3 JSON; EPSG:4326 | ID_24, ID_27, ID_28 | clean | X | https://opentransportdata.swiss/en/cookbook/road-traffic-cookbook/shared-mobility/ |
| 42 | Strava Metro | Strava | OSM street/path-segment edges, hourly bins, direction-split | National (global) | 2019–present, monthly | **free for academics via annual cohort — 2026 applications CLOSED**; attribution clause mandatory | web app + CSV/GeoJSON; EPSG:4326 | ID_24, ID_27, ID_10/ID_11 (revealed route preference) | clean | X | https://metro.strava.com/academics |
| 43 | Swiss National Cohort (SNC) | UZH/UNIBE consortium + BFS census linkage | **geocoded residential address (building level)** for the entire resident population | National, 6.8 M+ persons | 1990 & 2000 censuses + registry census 2010–, mortality/emigration linkage | **restricted** — project application + data-transfer agreement | tabular + building geocode; EPSG:2056 | ID_22, ID_23 | clean | R | https://www.swissnationalcohort.ch/ |
| 44 | Swiss-SEP neighbourhood index | SNC | **overlapping neighbourhoods of the 50 nearest households around each geocoded building** — the finest socio-economic geometry in CH | National, every geocoded building | v1 (2000 census), later versions | on request for research via SNC | index value per building; EPSG:2056 | **ID_23**, ID_29 | clean | R | https://www.swissnationalcohort.ch/swiss-sep/ |
| 45 | BFS individualised data extracts / microdata (Einzeldaten) | BFS | individual record level (person, building, establishment) — the true resolution ceiling | National | per survey | **request only.** Chargeable per the federal fee ordinance; free/reduced possible. Data-protection contract required. Terms negotiated per project | negotiated | any of the hectare products at full resolution | clean | F1 | https://www.bfs.admin.ch/bfs/de/home/dienstleistungen/forschung/individ-datenauswertung.html |
| 46 | MZMV — Mikrozensus Mobilität und Verkehr (georeferenced individual data) | BFS + ARE | **individual trip stages with coordinates**; household coordinates | National, ~55–57k households (2021; exact n depends on wave and cantonal boost samples) | 1974–2021, 5-yearly; next wave 2026 | **application form + data-protection contract with BFS**; free for federal-mandate and qualifying research, otherwise priced by detail | SPSS/CSV + coordinates; EPSG:2056 | **ID_22**, ID_24, ID_27, ID_28 | clean | X, R | https://www.are.admin.ch/are/de/home/mobilitaet/grundlagen-und-daten/mzmv/datenzugang.html |
| 47 | intervista Footprints panel | intervista AG | continuous GPS/wifi/geofence traces (individual trajectory) | National, panel n ≈ 4,000; >1 M measurement-days/yr | daily, since 2018 | **commercial** (custom analyses / study contracts) | vendor-defined | **ID_22 (resident vs visitor recurrence)**, ID_24, ID_29 | clean | X | https://www.intervista.ch/en/panels-for-market-research/footprints-research-panel |
| 48 | Swisscom Mobility Insights | Swisscom | **not publicly documented** — aggregated from ~6 M SIM cards; historically antenna/grid aggregates. **Resolution must be confirmed with the vendor** | National | continuous | **commercial, contract required**; no public price list | vendor-defined | ID_24, ID_29, ID_15 | clean | X | https://www.swisscom.ch/en/business/enterprise/offer/platforms-applications/data-driven-business/mobility-insights-data.html |
| 49 | Baumkataster Stadt Zürich | Grün Stadt Zürich | individual tree point, stem centre surveyed tachymetrically, **accuracy <1 cm–30 cm** | Partial — city of Zürich | since 2001, ~annual update | open, no registration, **CC0** | SHP/GeoJSON/GPKG/KML/DXF + WFS/WMS/WMTS; EPSG:2056 | ID_04, ID_09, ID_26, ID_07 | clean | M, C | https://data.stadt-zuerich.ch/dataset/geo_baumkataster |
| 50 | Bauminventar Zürich (incl. 3D) | Grün Stadt Zürich | individual tree point + 3D crown model (merges Baumkataster + swisstopo TLM3D) | Partial — city of Zürich | periodic | open, CC0 | SHP/GeoJSON/GPKG, 3D; EPSG:2056 | ID_04, ID_07, ID_02 | clean | M, C | https://data.stadt-zuerich.ch/dataset/geo_bauminventar |
| 51 | Baumersatz Zürich (tree replacement register) | Grün Stadt Zürich | tree point | Partial — city of Zürich | rolling | open | SHP/GeoJSON; EPSG:2056 | ID_21, ID_04 | clean | M | https://data.stadt-zuerich.ch/dataset/geo_baumersatz |
| 52 | Geschützte Einzelbäume Zürich | Stadt Zürich | tree point + legal protection status | Partial — city of Zürich | rolling | open | SHP/GeoJSON; EPSG:2056 | **ID_31**, ID_20, ID_05 | clean | M | https://data.stadt-zuerich.ch/dataset/geo_geschuetzte_einzelbaeume |
| 53 | Einzelbäume Kanton ZH 2017/18 + 2021/22 (OGD) | Kanton Zürich | individual tree points, canton-wide (LiDAR / remote-sensing derived) | Partial — canton Zürich | two epochs | open | vector; EPSG:2056 | ID_04, ID_07, ID_21 (change between epochs) | clean | M | https://data.stadt-zuerich.ch/dataset/ktzh_einzelbaeume_2021_2022__ogd_ |
| 54 | Sitzbankkataster Zürich (bench cadastre) | Grün Stadt Zürich + Tiefbauamt | **individual bench point + bench model type + address** | Partial — city of Zürich (excl. private + forest benches) | annual update | open, **CC0** | DXF/GPKG/GeoJSON/SHP + WFS/WMS/WMTS; EPSG:2056 | **ID_15, ID_26, ID_14**, ID_24 | clean | M | https://data.stadt-zuerich.ch/dataset/geo_sitzbankkataster_ogd |
| 55 | Öffentliche Beleuchtung Zürich (street-lighting luminaires) | ewz / Stadt Zürich | **individual luminaire point + type + orientation angle**, tachymetry/GPS surveyed | Partial — city of Zürich | **weekly** update | open, CC0 | CSV/DXF/GPKG/GeoJSON/SHP + WFS/WMS/WMTS; EPSG:2056 | **ID_14**, ID_09, ID_08 | clean (conceptual overlap only with the LABES VIIRS night-light indicator — different measurement) | M | https://data.stadt-zuerich.ch/dataset/geo_oeffentliche_beleuchtung_der_stadt_zuerich |
| 56 | Brunnen Zürich (public fountains) | Stadt Zürich | point per fountain | Partial — city of Zürich | rolling | open | SHP/GeoJSON; EPSG:2056 | ID_15, ID_26, ID_20 | clean | M | https://data.stadt-zuerich.ch/dataset/geo_brunnen |
| 57 | POI öffentliche Spielplätze Zürich | Stadt Zürich | point per playground | Partial — city of Zürich | rolling | open | SHP/GeoJSON; EPSG:2056 | ID_26, ID_28, ID_24 | clean | M | https://data.stadt-zuerich.ch/dataset/geo_poi_oeffentliche_spielplaetze |
| 58 | Grünflächen Zürich | Grün Stadt Zürich | polygon per green space | Partial — city of Zürich | rolling | open | SHP/GeoJSON; EPSG:2056 | ID_04, ID_28 | clean | M | https://data.stadt-zuerich.ch/dataset/geo_gruenflaechen |
| 59 | Fuss- und Velowegnetz Zürich | Stadt Zürich | line network (pedestrian + cycle) | Partial — city of Zürich | rolling | open, CC0 | SHP/GeoJSON/DXF; EPSG:2056 | **ID_27**, ID_28 | clean | M, C | https://data.stadt-zuerich.ch/dataset/geo_fuss__und_velowegnetz |
| 60 | 3D-Stadtmodell + 3D-Dachmodell LoD2 Zürich, incl. historical year-end states | Stadt Zürich | building-level 3D geometry (LoD2 roofs) | Partial — city of Zürich | annual snapshots + historic series | open since 2018, free | CityGML / 3D formats; EPSG:2056 | ID_06, ID_07, ID_01, ID_21 | clean | C | https://data.stadt-zuerich.ch/dataset?tags=3d-stadtmodell |
| 61 | GWZ — Gebäude- und Wohnungsregister der Stadt Zürich (GWR data model) | Stadt Zürich | building + dwelling level, incl. construction year, renovation, dwelling count/area | Partial — city of Zürich | **daily** update | open | CSV/GeoJSON; EPSG:2056 | **ID_21**, ID_20, ID_25, ID_29 | clean (a city mirror of the federal GWR register) | M | https://data.stadt-zuerich.ch/dataset/geo_gebaeude__und_wohnungsregister_der_stadt_zuerich__gwz__gemaess_gwr_datenmodell |
| 62 | Denkmalschutzobjekte ZH — Objektliste + Polygone + Inventarblätter (PDF) + archäologische Zonenpläne | Kanton Zürich, Archäologie und Denkmalpflege | object point + object/surroundings polygon; archaeology = polygon | Partial — canton Zürich | rolling | open; CSV + PDFs direct, vectors via Geodatenshop; PDFs CC BY 4.0 | CSV, SHP/GPKG, WMS, WFS; EPSG:2056 | **ID_20**, ID_21, ID_17, ID_18, ID_05 | clean | C | https://ad.zh.ch/ogd/ |
| 63 | Baugesuche im Kanton Zürich (building-permit applications) | Kanton Zürich, FK OGD | georeferenced project location + BFS no. + cadastral parcel no.; names/addresses stripped | Partial — canton Zürich (all municipalities) | **daily automated harvest since autumn 2024 only**; source gazette retains ~1 year — **no historical depth** | open download | GeoPackage + CSV/GeoJSON; EPSG:2056 | **ID_29**, ID_21, ID_24, ID_31 | clean | C, M | https://opendata.swiss/de/dataset/baugesuche-im-kanton-zurich |
| 64 | Lärmbelastungskataster Strassenlärm ZH (LBK, sonROAD18) | Kanton Zürich AWEL | noise level **per building façade** / emission road segment | Partial — canton Zürich | periodic remodelling | geodata via Geodatenshop; model doc public | SHP/GPKG, WMS; EPSG:2056 | ID_09, ID_14 | AMBER — sonROAD/sonBASE modelling lineage (see §2.3) | C | https://www.zh.ch/de/umwelt-tiere/laerm-schall/strassenlaerm/verkehr-laermbelastung.html |
| 65 | Strassenlärm LärmProfil 3D / Strassenlärmemissionen für Bauherren (3D), Zürich | Stadt Zürich | **3D façade/height-point noise** + emission lines, buildings, barriers, land cover (sonROAD18 / ISO 9613-2 input pack) | Partial — city of Zürich | published 2023; cadence unconfirmed | open download (OGD) | 3D vector packs; EPSG:2056 | ID_09, ID_14 | AMBER — sonROAD lineage | M | https://www.stadt-zuerich.ch/geodaten/download/Strassenlaermemissionen_fuer_Bauherren |
| 66 | Strassenlärmkataster der Stadt Zürich | Stadt Zürich | road-segment / receptor level | Partial — city of Zürich | rolling | open download | vector; EPSG:2056 | ID_09, ID_14 | AMBER — sonROAD lineage | M | https://data.stadt-zuerich.ch/dataset/geo_strassenlaermkataster_der_stadt_zuerich |
| 67 | Bauinventar Kanton Bern — heritage building inventory | Kanton Bern, Denkmalpflege / AGI | **per-building object** (point/polygon + descriptive record) | Partial — **all municipalities of canton BE since 2010** | rolling revision | open (opendata.swiss + geoportal) | SHP/INTERLIS, WMS; EPSG:2056 | **ID_20, ID_21, ID_17, ID_19, ID_18** | clean | C | https://opendata.swiss/de/dataset/bauinventar |
| 68 | NUPLA — kommunale Nutzungsplanung + Lärmempfindlichkeitsstufen + kommunale Waldbaulinien, BE | Kanton Bern, AGI | parcel-level zone polygon; noise-sensitivity level per zone | Partial — canton BE, **explicitly incomplete, still under construction** | rolling | open | SHP/INTERLIS, WMS; EPSG:2056 | ID_31, ID_25, ID_29, ID_09 | AMBER — LABES neu_20 upstream | C | https://opendata.swiss/de/dataset/kommunale-nutzungsplanung |
| 69 | Baumkataster Stadt Bern | Stadtgrün Bern / Geoinformation Stadt Bern | individual tree point; deciduous / coniferous / fruit distinction | Partial — city of Bern | rolling | open via geoportal | FGDB/JSON/SQLITE; **CRS not documented on the OGD page** (EPSG:2056 assumed) | ID_04, ID_07, ID_26 | clean | M, C | https://map.bern.ch/geoportal/#/produkt/Baumkataster |
| 70 | Baumkataster BS: Baumbestand (100052) | Stadtgärtnerei Basel-Stadt + Gemeinde Riehen | individual tree point, **>28,000 trees**, species, age, and **crown/shadow extent surveyed by laser** | Partial — canton Basel-Stadt (city + Riehen) | rolling | open + API | SHP/KML/**Parquet**/XLS/RDF/Turtle/GeoJSON; EPSG:2056 | ID_04, ID_07, ID_26, ID_09 | clean | M, C | https://data.bs.ch/explore/dataset/100052/ |
| 71 | Baumkataster BS: Fäll- und Baumersatzliste (100054) | Stadtgärtnerei Basel-Stadt | individual tree point; protected trees due for felling/replacement within 6 months | Partial — Basel-Stadt | rolling, forward-looking 6 months | open + API | as above; EPSG:2056 | **ID_21**, ID_31 | clean | M | https://data.bs.ch/explore/dataset/100054/ |
| 72 | Solarkataster BS: Solarpotenzial (100382) / federal sonnendach.ch | Kanton Basel-Stadt / SFOE | **per roof-surface polygon**, kWh/m²; modelled from DSM/DTM + swissBUILDINGS3D | Partial — BS (federal equivalent nationwide) | model vintage | open + API | GeoJSON/SHP; EPSG:2056 | ID_07 (3D massing), ID_06 | clean | M | https://data.bs.ch/explore/dataset/100382/ |
| 73 | Schulwegsicherheit: Fusswege BS (100056) | Kanton Basel-Stadt | line geometry of assessed school-route footpaths | Partial — Basel-Stadt | periodic | open | GeoJSON/SHP; EPSG:2056 | **ID_14**, ID_27 | clean | M | https://data.bs.ch/explore/dataset/100056/ |
| 74 | Inventaire cantonal des arbres isolés (SIPV_ICA_ARBRE_ISOLE) | SITG / Canton de Genève (OCAN / SIPV) | individual tree point, **29 attributes** incl. DIAMETRE_1M, HAUTEUR_TOTALE, DIAMETRE_COURONNE, VITALITE, STADE_DEVELOPPEMENT, DATE_OBSERVATION; accuracy **~1 m recent / ~25 m for 1976 records** | Partial — **entire canton GE**, every non-forest tree | base inventory **1976**, **weekly** updates since | open ("accès libre", federal diffusion level A) | CSV/SHP/GDB + WMS/WFS/ArcGIS REST; EPSG:2056 | ID_04, ID_07, ID_02, **ID_21 (50-yr observation series)**, ID_10 | clean | C, M | https://sitg.ge.ch/donnees/sipv-ica-arbre-isole |
| 75 | Mobilier urbain GE (benches, bus shelters, bins, barriers) | SITG / Ville de Genève | point per furniture object | Partial — canton / Ville de Genève | rolling; cadence unconfirmed | open download | GDB/GML/KML/SHP + ESRI REST; EPSG:2056 | **ID_15**, ID_26, ID_14 | clean | M | https://sitg.ge.ch/donnees/otc-marquage-reg-mobilier |
| 76 | Bâtiments hors-sol GE (CAD_BATIMENT_HORSOL) | Mensuration officielle / SITG | building polygon with construction period | Partial — canton GE | continuous cadastral maintenance since 2004 | open download | SHP/GDB + WMS/ArcGIS REST; EPSG:2056 | **ID_21**, ID_20, ID_06 | clean | M | https://sitg.ge.ch/donnees/cad-batiment-horsol |
| 77 | Historique des bâtiments hors-sol et sous-sol GE (CAD_BATIMENT_HISTO) | SITG | building polygon, **every geometric + attribute change since Dec 2003** | Partial — canton GE | **full change history 2003→present** | open download | SHP/GDB; EPSG:2056 | **ID_21 (direct measure of built change)**, ID_29 | clean | M | https://sitg.ge.ch/donnees/cad-batiment-histo |
| 78 | Bâtiments projetés GE (CAD_BATI_PROJET) | SITG | building polygon, planned/permitted but unbuilt | Partial — canton GE | rolling | open download | SHP/GDB; EPSG:2056 | **ID_29**, ID_21 | clean | M | https://sitg.ge.ch/donnees/cad-bati-projet |
| 79 | Mensuration — cadastre GE (parcelles, bâtiments, servitudes, adresses) | Canton de Genève | parcel / building / address point | Partial — canton GE | continuous | open | SHP/GPKG/WFS; EPSG:2056 | ID_31, ID_27, ID_06 | clean | C | https://sitg.ge.ch/cartes/cadastre |
| 80 | Graphe de la mobilité GE (GMO) — road/path graph + junctions | SITG | line network + junction points | Partial — **Grand Genève (cross-border into France)** | rolling | open download | SHP/GDB; EPSG:2056 | **ID_27**, ID_28 | clean | M | https://sitg.ge.ch/donnees/gmo-carrefour-region |
| 81 | Immissions de bruit du trafic routier en façades GE (SABRA "POD") | SABRA / SITG | **per-façade receptor point**, Lr(day)/Lr(night) dB(A) at window opening; sonROAD18 | Partial — canton GE | cadastre editions | open download + 3D viewer | vector points + 3D; EPSG:2056 | ID_09, ID_14 | AMBER — sonROAD18 lineage | M | https://sitg.ge.ch/donnees/sabra-bruit-routier-pod |
| 82 | Émissions de bruit sur les axes routiers GE (SABRA) | SABRA / SITG | road-segment line emissions | Partial — canton GE | cadastre editions | open download | vector; EPSG:2056 | ID_09, ID_14 | AMBER — sonROAD18 lineage | M | https://sitg.ge.ch/donnees/sabra-bruit-routier-emissions |
| 83 | Secteurs exposés au bruit GE (SPBR) | SITG | polygon noise-exposure sectors (planning designation under OPB) | Partial — canton GE | rolling | open download | vector; EPSG:2056 | **ID_31**, ID_09 | AMBER — OPB/sonBASE lineage | M | https://sitg.ge.ch/donnees/spbr-secteur-expose-au-bruit |
| 84 | Cadastre solaire du Grand Genève (roof) + Cadastre des façades solaires | HEPIA / SITG / SIG | **roof-plane and façade level**, built on 0.5 m DSM with tree + relief shading | Partial — canton GE + District de Nyon + Genevois français (~2000 km², **cross-border**) | ~2022 edition | open viewer + SITG download | raster/vector; EPSG:2056 | ID_29, ID_09, ID_21 (roof alteration) | clean | C | https://sitg.ge.ch/applications/cadastre-solaire |
| 85 | Recensement architectural VD (Objets, Sites, Jardins historiques) | État de Vaud, Monuments et Sites | **per-building polygon** keyed to the ECA fire-insurance number (joinable to GWR); points for non-ECA objects | Partial — canton VD, **~70,000 buildings photographed and described since 1974** | continuous since 1974 | published on asitvd.ch; per-object enquiry service also exists | SHP/GPKG, WMS; EPSG:2056 | **ID_20, ID_21, ID_17, ID_19, ID_18** | clean | C | https://viageo.ch/md/70a94b91-c936-4b7c-b148-f69cf762f715 |
| 86 | Arbres remarquables VD | État de Vaud, DGE-BIODIV | individual tree point | Partial — canton VD, **commune-by-commune build-out** under the 2019–2030 biodiversity plan | ongoing accretion | web platform; **bulk download terms not confirmed** | not confirmed | ID_04, ID_05, ID_20 | clean | C | https://arbrem.dge-vd.ch/ |
| 87 | Arbres — Lausanne (public trees, felling, projects, replacements, remarkable trees) | Ville de Lausanne (Parcs et domaines) | individual tree point with status categories | Partial — city of Lausanne | rolling | open download / geoportal | SHP / geoservices; EPSG:2056 | ID_04, **ID_05** (remarkable-tree class), ID_21 | clean | M | https://viageo.ch/md/ec6be318-2a1d-49bb-8511-238f9537a318 |
| 88 | Mobilier urbain (bancs publics) Lausanne | Service MAP, Ville de Lausanne | point per bench / furniture item | Partial — city of Lausanne | rolling | open download; commercial use allowed, attribution required | SHP + geoportal services; EPSG:2056 | **ID_15**, ID_26, ID_14 | clean | M | https://viageo.ch/md/91e1a4d7-ec94-3e54-993d-912663f236b7 |
| 89 | Guichet cartographique Ville de Lausanne (public WCs, dog areas, trees, pedestrian zones) | Ville de Lausanne, Service du cadastre | object-level vector | Partial — city of Lausanne + region | rolling | free interactive; downloadable subset on opendata.swiss (10 datasets in SHP at time of check) | SHP/WMS; EPSG:2056 | ID_15, ID_26, ID_27, ID_28 | clean | M | https://map.lausanne.ch/ |
| 90 | Baumkataster Winterthur | Stadtgrün Winterthur (GDIW) | individual tree point incl. species, **scientific name, planting year**; quality-assured + **versioned** | Partial — city of Winterthur | versioned, rolling | open download | vector + WMS; EPSG:2056 | ID_04, **ID_21 (planting year)**, ID_26 | clean | M | https://opendata.swiss/de/dataset/baumkataster |
| 91 | Baumkataster + Parkplatzkataster + kommunale Grundstücke, Zug | Kanton Zug, Geoinformation (+ communes) | individual tree point; parking-space point | Partial — canton ZG | rolling | open, direct download or geoservice | SHP, DXF, GeoPackage, GeoJSON, WMS/WFS; EPSG:2056 | ID_04, ID_24, ID_15, ID_31 | clean | C | https://www.geocat.ch/geonetwork/srv/api/records/693afe10-9457-4955-8c9f-ed1a0eea0c8b?language=eng |
| 92 | Bauinventar AG — Inventar der kommunalen Schutzobjekte | Kanton Aargau, Denkmalpflege | per-building object | Partial — canton AG, all municipalities | rolling | inventory published; **machine-readable download terms not confirmed** | not confirmed | **ID_20, ID_21, ID_17, ID_19** | clean | C | https://www.ag.ch/de/verwaltung/bks/kultur/kulturpflege/denkmalpflege/inventare/kommunale-schutzobjekte |
| 93 | Digitaler Lärmbelastungskataster SG — **sonROAD18 inputs + 3D basic data downloadable** | Kanton St. Gallen, Tiefbauamt | road emission segment + 3D building input for façade-level computation (recomputable by the user) | Partial — canton SG | periodic remodelling | open online selection + download | sonROAD18 inputs, 3D data; EPSG:2056 | ID_09, ID_14 | AMBER — sonROAD lineage | C | https://www.sg.ch/bauen/tiefbau/Laermbelastungskataster.html |
| 94 | Solarpotential / Gebäudeenergie viewer LU | Kanton Luzern | per-roof-surface suitability | Partial — canton LU | periodic | open viewer; **download terms not confirmed** | raster/vector; EPSG:2056 | ID_29, ID_21 | clean | C | https://map.geo.lu.ch/gebaeudeenergie/solarpotential/ |
| 95 | Fachplanung Stadtnatur OGD, Zürich | Grün Stadt Zürich | planning polygons | Partial — city of Zürich | plan-cycle | open download | vector; EPSG:2056 | ID_04, ID_31 | clean | M | https://data.stadt-zuerich.ch/dataset/geo_fachplanung_stadtnatur_ogd |
| 96 | Wildtierkorridore überregional | BAFU | corridor polygons/lines, 303 objects; legally secured after the Feb-2025 JSG revision | National | data status 2025 | open (opendata.swiss / BGDI) | SHP/GPKG; EPSG:2056 | **ID_27 (ecological permeability)**, ID_04 | clean | F2 | https://opendata.swiss/en/dataset/wildtierkorridore-uberregional |
| 97 | Trockenwiesen und -weiden (TWW, dry meadows) | BAFU | **parcel-fine polygons** (field-mapped) | National | 2025 | open (BGDI) | SHP/GPKG; EPSG:2056 | ID_04, ID_05, ID_02 | clean (biotope inventory = biological criteria, not landscape-perception criteria) | F2 | https://data.geo.admin.ch/browser/index.html#/collections/ch.bafu.bundesinventare-trockenwiesen_trockenweiden |
| 98 | Amphibienlaichgebiete | BAFU | site polygons, often sub-hectare | National | 2025 | open (BGDI) | SHP/GPKG; EPSG:2056 | ID_04, ID_05 | clean | F2 | https://data.geo.admin.ch/browser/index.html#/collections/ch.bafu.bundesinventare-amphibien |
| 99 | Hochmoore + Flachmoore (raised / fen mires) | BAFU | object polygons at habitat-boundary precision | National | data status 2025 | open (BGDI) | SHP/GPKG; EPSG:2056 | ID_04, ID_05 | clean | F2 | https://www.bafu.admin.ch/de/biodiversitaet-geodaten |
| 100 | Auengebiete (floodplains) | BAFU | object polygons | National | 2022 | open (BGDI) | SHP/GPKG; EPSG:2056 | ID_04, ID_05 | clean | F2 | https://data.geo.admin.ch/browser/index.html#/collections/ch.bafu.bundesinventare-auen |
| 101 | Ökomorphologie der Fliessgewässer (Stufe F) | BAFU + cantons | river reach segments (line, ~10² m reaches) with naturalness class | National (cantonal completeness varies) | base 2013+, cantonal updates | open (opendata.swiss) | SHP + **GeoParquet**; EPSG:2056 | ID_04, **ID_17 (channel naturalness)**, ID_09 | clean | F2 | https://opendata.swiss/de/dataset/okomorphologie-der-fliessgewasser |
| 102 | Bestockungskarte entlang Fliessgewässer und Seeufer (riparian vegetation) | BAFU | line/polygon along watercourses and lake shores | National | recent | open (opendata.swiss) | SHP/GPKG; EPSG:2056 | ID_04, ID_07, ID_12 | clean | F2 | https://opendata.swiss/de/dataset/bestockungskarte-entlang-fliessgewasser-und-seeufer |
| 103 | Jagdbanngebiete / Wasser- und Zugvogelreservate | BAFU | polygons | National | 2023 | open (BGDI) | SHP/GPKG; EPSG:2056 | ID_31, ID_04 | clean | F2 | https://www.bafu.admin.ch/de/biodiversitaet-geodaten |
| 104 | Biosphärenreservate / Ramsar / Smaragd / UNESCO Weltnaturerbe | BAFU | polygons | National | 2017 / 2011 / 2009 / 2008 (dated) | open (BGDI) | SHP/GPKG; EPSG:2056 | ID_31, ID_18, ID_05 | clean (international designations) | F2 | https://www.bafu.admin.ch/de/biodiversitaet-geodaten |
| 105 | BLN — Bundesinventar der Landschaften und Naturdenkmäler | BAFU | object polygons, 162 objects (each covering 10¹–10³ km²) | National | data status 2022 | open download (BGDI) | SHP/GPKG; EPSG:2056 | ID_05, ID_16, ID_31, ID_10 | **AMBER** — not LABES-computed, but the same BAFU landscape-policy lineage and an **expert landscape-VALUE judgment**; comparator only for ID_05/ID_10/ID_16/ID_17 | F2 | https://www.bafu.admin.ch/de/bln |
| 106 | Moorlandschaften (mire landscapes) inventory | BAFU | object polygons | National | 2017 | open (BGDI) | SHP/GPKG; EPSG:2056 | ID_05, ID_16, ID_04 | **AMBER** — same as BLN | F2 | https://data.geo.admin.ch/browser/index.html#/collections/ch.bafu.bundesinventare-moorlandschaften |
| 107 | Pärke von nationaler Bedeutung + Swiss National Park | BAFU | park perimeter polygons (commune-aligned) | National (19 parks) | data status 2025 | open (BGDI) | SHP/GPKG; EPSG:2056 | ID_31, **ID_30 (parks are charter/vote-based)**, ID_18, ID_29 | AMBER (partial) — park designation partly uses landscape-quality argumentation adjacent to BAFU landscape policy; independent of LABES computation | F2 | https://data.geo.admin.ch/browser/index.html#/collections/ch.bafu.schutzgebiete-paerke_nationaler_bedeutung |
| 108 | SchweizMobil Wanderland / Veloland / Mountainbikeland + swissTLM3D Wanderwege | ASTRA + SchweizMobil + cantons / swisstopo | route line geometry, national/regional/local hierarchy, incl. barrier-free routes | National + FL | annual | open (geo.admin / opendata.swiss), attribution | vector + WMS/WMTS; EPSG:2056 | ID_27, ID_28, ID_12 | **RED for accessibility/recreation indicators** — this is the source family behind LABES ind35 "Erschliessung Fuss-/Wanderwege" | X, C | https://opendata.swiss/en/dataset/langsamverkehr-wanderland-schweiz |
| 109 | Cantonal Wanderweg / Fuss- und Wanderwegnetz layers | cantons (geobasisdaten) | line network | National via cantons | rolling | mostly open | SHP/GPKG, WMS; EPSG:2056 | ID_27, ID_28 | **RED** — LABES ind35 is built from exactly this | C | https://www.geodienste.ch/services |
| 110 | Cantonal Landschaftsschutz / LEK / Landschaftsqualitäts layers | cantons (planning + agriculture offices) | polygon | Partial — per canton | rolling | mostly open | SHP/GPKG; EPSG:2056 | ID_04, ID_05, ID_10, ID_17 | **AMBER** — downstream of federal landscape-monitoring doctrine (BLN, BAFU); exclude for landscape-quality indicators | C | https://www.geodienste.ch/services |

### Tier 2 — Fine raster / point cloud (10 cm – 25 m)

| # | dataset | provider | finest geometry | coverage | temporal | access | format + CRS | Rodewald indicator(s) | LABES risk | src | URL |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 111 | swissIMAGE 10 cm orthophoto mosaic | swisstopo | **10 cm GSD** (lowlands / major Alpine valleys), 25 cm in the Alps | National | 3-year cycle; ≥2017 downloadable, **older by email order** to geodata@swisstopo.ch | open (OGD, free) | GeoTIFF/COG; EPSG:2056 | ID_02, ID_04, ID_07 (plan-view complement to street level) | clean | F2 | https://opendata.swiss/de/dataset/swissimage-10-cm-digitale-orthophotomosaik-der-schweiz |
| 112 | swissALTI3D — DTM | swisstopo | **0.5 m** (also 2 m) bare-earth DTM | National + FL | 6-year refresh cycle | open (OGD, free) | GeoTIFF; EPSG:2056 / LN02 | **ID_03**, ID_07, ID_06 | clean | F2 — **NOT YET DOWNLOADED**: only the tile-URL list `ch.swisstopo.swissalti3d-IpCuIEGd.csv` is held; `dem_cache/` is empty | https://opendata.swiss/en/dataset/swissalti3d |
| 113 | swissSURFACE3D — classified LiDAR point cloud | swisstopo | airborne LiDAR, nominal ~15–20 pts/m², classified, 1 km² tiles | National + FL since 2024; **latest-generation LiDAR (Jan 2026) for SZ, parts of AI/AR/GL/SG + FL** | acquisition 2017–2024; new generation rolling from 2026 | open (swisstopo OGD, free since 1.3.2021) | .LAS (zipped) / **.COPC**; EPSG:2056 + LN02 | **ID_07 (sky-view/viewshed)**, ID_06, ID_02, ID_03 | clean | F2 | https://www.swisstopo.admin.ch/de/hoehenmodell-swisssurface3d |
| 114 | Lebensraumkarte der Schweiz / **Habitat Map v1.1 (TypoCH)** | WSL (BAFU-funded) | **1 m raster, wall-to-wall**, TypoCH habitat types to level 2–3 | National | v1.0 2022, **v1.1 2024**; continual improvement | open via EnviDat (DOI 10.16904/envidat.515); **exact licence not confirmed — verify on EnviDat** | GeoTIFF; LV95 | **ID_04, ID_02, ID_05** | clean (remote-sensing measurement, ecological typology) | F2 | https://www.envidat.ch/dataset/the-habitat-map-of-switzerland-v1-1 |
| 115 | Vegetationshöhenmodell NFI (VHM) — vegetation height | WSL / NFI + swisstopo | **1 m raster** vegetation height (ADS stereo DSM − swissALTI3D, buildings masked via TLM) | National | **~1/6 of CH refreshed annually** (leaf-on May–Oct); **historical VHM also published** | open (opendata.swiss / EnviDat) | GeoTIFF; EPSG:2056 | **ID_07, ID_06**, ID_04, ID_12 | clean | F2 | https://opendata.swiss/en/dataset/vegetationshohenmodell-lfi |
| 116 | Baumhöhen 2022 (CHM aus LiDAR), Zürich | GIS Stadt Zürich | **50 cm raster**, vegetation >3 m (LAS class 5) minus DTM2022 | Partial — city of Zürich | 2018 + 2022 editions (cantonal LiDAR ~4-yr cycle) | open download, CC0 | GeoTIFF + WMS/WMTS; EPSG:2056 | ID_04, **ID_07**, ID_02, ID_06, ID_21 (2018↔2022 difference) | clean — **structurally independent** of LABES's NDVI-based greening indicators (LiDAR height vs spectral index) | M | https://data.stadt-zuerich.ch/dataset/geo_baumhoehen_2022__chm_aus_lidar_ |
| 117 | Modèle numérique de surface de canopée (MNC) 2023 | Canton de Genève | raster, **sub-metre (0.5 m class DSM-derived)** | Partial — canton GE | state 2023 (published 2025); episodic | open | GeoTIFF; EPSG:2056 | ID_04, ID_07, ID_12 | clean | C | https://sitg.ge.ch/donnees/sipv-ica-mnc-2023 |
| 118 | Cantonal LiDAR VD | État de Vaud, DGIM cadastre | point cloud + derived rasters | Partial — canton VD | campaign-based | order/download via cantonal geodata service | LAS/GeoTIFF; EPSG:2056 | ID_07, ID_03, ID_04 | clean | C | https://www.vd.ch/territoire-et-construction/cadastre-et-geoinformation/geodonnees/altimetrie-lidar/technologie-lidar |
| 119 | SITN Neuchâtel dedicated LiDAR geoportal | Canton de Neuchâtel, SITN | point cloud + derived products | Partial — canton NE | campaign-based | free consultation; **download by order — confirmation email with a link valid one month** | SHP/GPKG/LAS, WMS/WFS; EPSG:2056 | ID_03, ID_07 | clean | C | https://sitn.ne.ch/ |
| 120 | sonBASE — road traffic noise Lr_Tag / Lr_Nacht | BAFU (Lärm/NIR) | **10 × 10 m raster**, receiver height 4.0 m (from swissBUILDINGS3D + swissTLM3D + swissALTI3D) | National, ~45,000 km of road | reference 2021 (traffic counts); irregular | **open (Opendata BY)**, free | **GeoTIFF; EPSG:2056** | ID_09, ID_14, ID_08 | clean — different BAFU division (noise), not landscape monitoring. *Caveat: if a "quiet areas" LABES indicator is invoked, sonBASE becomes a shared input* | F2 | https://data.geo.admin.ch/browser/index.html#/collections/ch.bafu.laerm-strassenlaerm_tag |
| 121 | sonBASE — rail noise Lr_Tag / Lr_Nacht | BAFU | **10 × 10 m raster**, ~4,000 km rail | National | 2021 | open (Opendata BY) | GeoTIFF; EPSG:2056 | ID_09, ID_14 | clean (same caveat) | F2 | https://data.geo.admin.ch/browser/index.html#/collections/ch.bafu.laerm-bahnlaerm_tag |
| 122 | meteoblue Sommerbericht / Klimadaten — urban climate model, Zürich | meteoblue AG × Stadt Zürich | **10 × 10 m air-temperature raster** (MCCM, fused from the city sensor network since 2019 + satellite + ML) | Partial — city of Zürich | since 2019; annual summer reports | open download | GeoTIFF; EPSG:2056 | **ID_09**, ID_14, ID_08 | clean | M | https://data.stadt-zuerich.ch/dataset/geo_meteoblue_sommerbericht |
| 123 | PolluMap — NO₂ / PM10 / PM2.5 / black carbon immissions | BAFU | **20 m raster for NO₂ (2020 onward)**; 100 m for the base map / other pollutants | National + Liechtenstein | 2015, 2020, 2030 (scenario) | open via BAFU topic page; some derivatives via cantonal portals. **Direct bulk-download terms not confirmed** | raster; EPSG:2056 | ID_09, ID_14 | clean | F2 | https://www.bafu.admin.ch/bafu/de/home/themen/luft/zustand/daten/luftbelastung--modelle-und-szenarien.html |
| 124 | FPRE Mikro-Lageratings / Mikro-Lageindikatoren | Fahrländer Partner Raumentwicklung | **~80 indicators on a nationwide 25 × 25 m grid**; ratings per address for 7 use classes | National | annual refresh | **commercial licence / API** | vendor API + grid; EPSG:2056 | ID_28, ID_14, ID_10 (view sub-rating), ID_29 | clean | X | https://fpre.ch/marktdaten/standortdaten-und-ratings/mikro-lageratings/ |
| 125 | Wüest Partner micro-location rating | Wüest Partner | **25 × 25 m grid, ~4.9 M cells over the settlement area**; residential + commercial | National (settlement area) | periodic | **commercial**; licence terms not published | vendor products; EPSG:2056 | ID_28, ID_10, ID_14, ID_29 | clean | X | https://wuestpartner.com/data/ratings |
| 126 | **LABES rasters + the 36 indicators** (Zersiedelung, Lichtemissionen, Abgeschiedenheit, Anlagefreiheit, Naturüberlassene Flächen, Versiegelung, Zerschneidung, …) | BAFU (+ WSL) | mixed: 12.5 m – 500 m rasters, municipality polygons | National | ~2007 onward, indicator-specific | open / **already held** | GeoTIFF + parquet; EPSG:2056 / LV03 | — | **RED — EXCLUDE.** These are the LABES indicators themselves | F2 (**HELD** `geodata/LABES/`, `geodata/external/labes_rasters/`) | — |
| 127 | Zeitreise: Siegfriedkarte / Dufourkarte / Landeskarte time series | swisstopo | georeferenced raster map sheets 1:25,000 / 1:50,000 / 1:100,000; **~8,000 sheets** | National | **1844 → present** (Dufour 1845–1939, Siegfried 1870–1949, LK 1938–) | open: WMTS/WMS via BGDI; digital sheets orderable | raster tiles; EPSG:2056 / 3857 | **ID_21, ID_20, ID_17** (persistence of structure over 150 yr) | clean | F2 | https://www.swisstopo.admin.ch/de/zeitreise-kartenwerke |
| 128 | Klimamodell ZH 2024 (Analyse- / Bewertungs- / Planungshinweiskarten) | Kanton Zürich (AWEL) | raster analysis maps + vector evaluation maps; **cell size unconfirmed** | Partial — canton Zürich | 2018 + 2024 editions | open download | raster + vector; EPSG:2056 | ID_09, ID_14 | clean | M | https://www.zh.ch/de/umwelt-tiere/klima/klimakarte-daten.html |
| 129 | Fachplanung Hitzeminderung OGD + Teilplan Hitzeminderung Rasterkarte, Zürich | Stadt Zürich | raster + planning polygons (cold-air system, relief system) | Partial — city of Zürich | plan-cycle | open download | raster/vector; EPSG:2056 | ID_09, ID_14, ID_31 | clean | M | https://data.stadt-zuerich.ch/dataset/geo_fachplanung_hitzeminderung_ogd |
| 130 | Lärmbelastung Aussenräume Zürich (noise load on parks/squares) | Stadt Zürich (UGZ/GSZ) | raster/polygon over outdoor public spaces; sonROAD18; **exact cell size unconfirmed** | Partial — city of Zürich | model vintage; cadence unconfirmed | open download (OGD) | raster/vector; EPSG:2056 | ID_09, ID_14, ID_08 | AMBER — sonROAD/sonBASE lineage | M | https://data.stadt-zuerich.ch/dataset/geo_laermbelastung_aussenraeume |
| 131 | Emissionskataster Luftschadstoffe und Treibhausgase, Zürich | UGZ Stadt Zürich | gridded emission cadastre; **cell size unconfirmed** | Partial — city of Zürich | periodic | open download | raster/vector; EPSG:2056 | ID_09 | clean | M | https://data.stadt-zuerich.ch/dataset/geo_emissionskataster_luftschadstoffe_und_treibhausgase |
| 132 | European scenicness layer (Chen, Pelser, Lohrmann, Weinand, McKenna 2026) | RWTH Aachen / FZJ + ETH | continental raster; **exact cell size not confirmed** | National (29 European countries incl. CH) | published 2026 | journal article; **data/raster release not confirmed** | raster | ID_10, ID_05 | clean | R | https://www.sciencedirect.com/science/article/pii/S2666546826000789 |

### Tier 3 — Exact point, sparse sampling (sensor station, counter, POI, survey locality)

| # | dataset | provider | finest geometry | coverage | temporal | access | format + CRS | Rodewald indicator(s) | LABES risk | src | URL |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 133 | Automatische Fussgänger- und Velozählung Zürich (Viertelstundenwerte) + Standorte | Tiefbauamt Stadt Zürich | ~20–25 fixed counting cross-sections, direction-separated, **15-minute values**; separate point-geometry layer | Partial — city of Zürich | **bikes since 2009, pedestrians since 2012**; daily update | open download + API, CC0 | CSV/JSON + station GeoJSON/SHP/GPKG; EPSG:2056 / 4326 | **ID_24**, ID_27, ID_14 | clean | M, C, X | https://data.stadt-zuerich.ch/dataset/ted_taz_verkehrszaehlungen_werte_fussgaenger_velo |
| 134 | Verkehrszähldaten Velos und Fussgänger BS (100013) + Standorte der Zählstellen (100038) | Kanton Basel-Stadt (BVD) | permanent + short-term counting-station points, incl. FLIR; **hourly**, pedestrian counts monthly-corrected | Partial — canton BS | **from year 2000**; current + last year via API/table, **full history via bulk CSV only** | open (Opendatasoft) + API | CSV/JSON + GeoJSON/SHP; EPSG:2056 / 4326 | **ID_24**, ID_27 | clean | M, C, X | https://data.bs.ch/explore/dataset/100013/ |
| 135 | Verkehrszähldaten motorisierter Individualverkehr BS (100006) | Kanton Basel-Stadt | station point, hourly | Partial — canton BS | long series | open + API | CSV | ID_09, ID_14, ID_27 | clean | M | https://data.bs.ch/explore/dataset/100006/ |
| 136 | Other cantonal / municipal footfall & cycle counters (SG, BE, LU, GE, VD, TG…) | various | station point / street cross-section | Partial — patchwork of cities and cantons | varies | open, portal-by-portal; **22 datasets match "frequenz", 19 match "passanten"** on opendata.swiss (measured 2026-08-04) | CSV/API; EPSG:2056 | ID_24, ID_27 | clean | X, C | https://opendata.swiss/ |
| 137 | ASTRA road-traffic counters (real-time) + SARTC | ASTRA / FEDRO | ~500 counting-station points | National — motorways / federal roads only | real-time 1-min (**no history retained**); monthly + annual back-series | open real-time platform; historic as Excel | JSON/SOAP + XLSX; EPSG:2056 | ID_09, ID_14, ID_27 | clean | X | https://opentransportdata.swiss/en/road-traffic/ |
| 138 | Lokalklima-Monitoring / Stadtklima — LoRa air-temperature + humidity network | Kanton Zürich AWEL (+ meteoblue for Stadt Zürich) | **point sensors**, ~40–50 stations (~30 Zürich/Winterthur, 15 other urban, 3 rural) | Partial — canton ZH, urban emphasis | **continuous since spring 2019**, near-real-time | open (opendata.swiss) | CSV/API; station points EPSG:2056 | ID_09, ID_14, ID_26 | clean | C | https://www.zh.ch/de/umwelt-tiere/klima/klimakarte-daten/monitoring.html |
| 139 | Smart Climate Luftklima BS (100009) | Smart Regio Basel / meteoblue / IWB / Sensirion / Lufthygieneamt beider Basel | **~150 LoRaWAN sensor points**, hourly air temperature + precipitation | Partial — Basel region (city + surroundings) | hourly, ongoing since pilot | open + API; raw + unvalidated | CSV/JSON/GeoJSON | **ID_09**, ID_08, ID_14 | clean | M | https://data.bs.ch/explore/dataset/100009/ |
| 140 | Smart Climate Feinstaubmessungen BS (100081) | Smart Regio Basel | ~15 sensor points, hourly PM2.5 (unvalidated) | Partial — Basel region | hourly, ongoing | open + API | CSV/JSON | ID_09 | clean | M | https://data.bs.ch/explore/dataset/100081/ |
| 141 | Smart Climate Schallpegelmessungen BS (100087) | Smart Regio Basel | ~15 sensor points, hourly **MEASURED Leq** | Partial — Basel region | hourly, ongoing | open + API; unvalidated | CSV/JSON | ID_09, ID_14 | **clean — this is *measured* sound, fully independent of the sonBASE/sonROAD modelled-noise lineage.** The only such source in the survey; use it as the falsifier for every modelled-noise result | M | https://data.bs.ch/explore/dataset/100087/ |
| 142 | Luftschadstoffmessung Stundenwerte, Zürich (UGZ network) | UGZ Stadt Zürich | station point, hourly | Partial — city of Zürich, few stations | long time series | open download + API | CSV/JSON | ID_09 | clean | M | https://data.stadt-zuerich.ch/dataset/ugz_luftschadstoffmessung_stundenwerte |
| 143 | CO₂-Sensoren Innenräume Stadtverwaltung St. Gallen | Stadt St. Gallen | per-room sensor, hourly aggregate | Partial — city of SG, **indoor only — poor fit for a street-level corpus** | hourly, ongoing | open + API | CSV/JSON | ID_09 (weak) | clean | M | https://opendata.swiss/de/dataset/co2-sensoren-in-den-innenraumen-der-stadtverwaltung-st-gallen |
| 144 | GTFS static timetable (Fahrplan) | opentransportdata.swiss (SKI+/BAV) | stop point (~26k stops) + trip/frequency per stop | National, all TU | annual feed (2026 current) + archive of prior years | open download; API token for some endpoints | GTFS zip; EPSG:4326 | ID_28, ID_24 | clean | X | https://opentransportdata.swiss/en/cookbook/timetable-cookbook/gtfs/ |
| 145 | **Ist-Daten (ACTUAL arrivals/departures) archive** | opentransportdata.swiss | **per stop × per trip × per day — realised, not scheduled** | National | **daily files, multi-year archive** | open download | CSV; stop IDs → DiDok/geo | **ID_24 (service intensity actually delivered)**, ID_28 | clean | X | https://archive.opentransportdata.swiss/actual_data_archive.htm |
| 146 | SBB Passagierfrequenz (Ein-/Aussteigende an Bahnhöfen) | SBB open data portal | station point with `geopos`; **5,724 records** (SBB + BLS, MGB, MOB, RhB, SOB, SZU, Thurbo, TILO, TRAVYS, zb…) | National (participating TU only) | annual; last modified 2026-07-29 | open portal; **licence text is JS-rendered — not confirmed** | JSON/CSV/GeoJSON via Opendatasoft API; EPSG:4326 | ID_24, ID_28 | clean | X | https://data.sbb.ch/explore/dataset/passagierfrequenz/ |
| 147 | search.ch / local.ch directory API | localsearch (Swisscom Directories) | business/person entry + street address + category | National | continuous | **API key required; restrictive ToU** (no sub-licensing, no derived proprietary rights, access revocable) — clear with the provider before research use | JSON/XML; EPSG:4326 | ID_25, ID_28 | clean | X | https://tel.search.ch/api/help |
| 148 | Google Places / Places Aggregate API | Google | POI point, review counts, "popular times" | National | live | **paid; caching prohibited beyond 30 days** (`place_id` exempt) → **cannot be warehoused as a research layer** | JSON; EPSG:4326 | ID_24, ID_25 | clean | X | https://developers.google.com/maps/documentation/places/web-service/policies |
| 149 | TripAdvisor Content API | TripAdvisor | POI point + review volume/rating | National (global) | live | partner/registration tiers; **current research terms could not be confirmed** | JSON; EPSG:4326 | ID_10, ID_24 | clean | X | https://www.tripadvisor.com/developers |
| 150 | Instagram location data | Meta | — | — | — | **effectively unavailable** — public location endpoints removed 2018/2020; Graph API is business-account-only with no location search | — | (would have been ID_24, ID_11) | clean | X | https://developers.facebook.com/docs/instagram-platform |
| 151 | Panoramio | Google | — | — | — | **defunct — shut down November 2016**; only third-party archived dumps survive | — | — | clean | X | https://en.wikipedia.org/wiki/Panoramio |
| 152 | Wikipedia pageviews per geolocated article | Wikimedia | inherits the article coordinate (point); **daily** counts per article per language | National (global) | daily since 2015 | open REST API, no key | JSON; EPSG:4326 | ID_18, ID_16, ID_11 | clean | X | https://meta.wikimedia.org/wiki/Research:Page_view |
| 153 | Wahllokale Kanton Basel-Stadt (100098) | Basel-Stadt | **polling-station point geometry**, incl. postal / electronic / in-person voter counts | Partial — Basel-Stadt | per ballot | open download | GeoJSON/SHP; EPSG:2056 | ID_30 (join layer + turnout mode) | clean | M | https://data.bs.ch/explore/dataset/100098/ |
| 154 | Vernehmlassungen BS (100516) — public-consultation register | Staatskanzlei Basel-Stadt | record level (consultation dossiers); geometry unconfirmed | Partial — Basel-Stadt | rolling | open download + API | CSV/JSON | **ID_30 — one of the very few direct records of participation processes in CH** | clean | M | https://data.bs.ch/explore/dataset/100516/ |
| 155 | Smarte Stadt St. Gallen — Projekte | Stadt St. Gallen | geolocated project records | Partial — city of St. Gallen | rolling | open download + API | CSV/JSON/GeoJSON | ID_30, ID_31 | clean | M | https://opendata.swiss/en/dataset/smarte-stadt-st-gallen-projekte |
| 156 | Sprachatlas der deutschen Schweiz (SDS), digitised | Uni Zürich / Uni Bern (Scherrer & Stoeckle) | **~565–573 survey localities as points**, 297 maps | Partial — German-speaking CH | fieldwork 1939–1958; digital v1 2012, v2 2014, v3 2019 | **free download**, citation required | ArcGIS Shapefile + tab-separated text (**CRS not stated**) | **ID_18**, ID_19, ID_17 | clean | R | https://www.dialektkarten.ch/mapviewer/swg/index.de.html |
| 157 | SADS — Syntactic Atlas of German-speaking Switzerland | Uni Zürich | survey locality points | Partial — German-speaking CH | survey 2000–2002; atlas 2019–2021 | viewer + downloads via dialektkarten.ch; **licence not stated** | Shapefile/TSV | ID_18 | clean | R | https://www.dialektkarten.ch/mapviewer/swg/index.de.html |
| 158 | dialektatlas.ch — new Swiss German dialect atlas | Uni Bern / Uni Zürich | locality points (ongoing survey) | Partial — German-speaking CH | 2020s, ongoing | project site; **data release terms not confirmed** | n/a | ID_18 | clean | R | https://dialektatlas.ch/projekt/ |
| 159 | AIS / NavigAIS (Sprach- und Sachatlas Italiens und der Südschweiz) | Jaberg & Jud; digitised Uni Padua / CNR | survey-point localities incl. **Ticino + Grisons Italian valleys** | Partial — southern CH + Italy | fieldwork 1919–1928, published 1928–1940; digitised 2010s | free online viewer; **bulk-download terms not confirmed** | scanned maps + navigation index | ID_18, ID_19 | clean | R | http://www3.pd.istc.cnr.it/navigais-web |
| 160 | ALAVAL — audiovisual atlas of Valaisan Francoprovençal | Uni Neuchâtel (CDER) | **25 survey points** (21 in the FP Valais area), video per item | Partial — Valais romand (~80 × 80 km) | surveys 1990s–2010s | **free online**, 235 maps | web video/maps | ID_18, ID_19 | clean | R | https://alaval.unine.ch/ |
| 161 | Dialäkt Äpp / Voice Äpp crowdsourced corpus | UZH + Uni Bern | **452 localities**, ~3,000 speakers, user-declared commune | Partial — German-speaking CH | 2013– | research corpus; **access terms not confirmed** | audio + tabular | ID_18, ID_22 | clean | R | https://www.semanticscholar.org/paper/fa8dc51ddd52dbdef9f8b006fff4c9010ca30312 |
| 162 | National PPGIS mapping of cultural ecosystem services | ETH / WSL (Zurich group) | **respondent-placed points**, analysed on a 1 km × 1 km grid | National — 8 regions, 449 respondents | Apr–Jun 2018 | paper open access; **underlying point data availability not stated** — request from authors | points (**CRS not stated**) | ID_04, ID_10, ID_11, ID_12, ID_24 | clean | R | https://pmc.ncbi.nlm.nih.gov/articles/PMC6722164/ |

### Tier 4 — Hectare grid (100 × 100 m)

| # | dataset | provider | finest geometry | coverage | temporal | access | format + CRS | Rodewald indicator(s) | LABES risk | src | URL |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 163 | STATPOP — Population & Households statistics, geodata | BFS GEOSTAT | **hectare (RELI = SW-corner coords)**; underlying records geocoded **per building via EGID** — finer only under contract | National | 2010→present, **annual** | open download. **Absolute values 1–3 clustered to "3"**; **unclustered hectare data available for statistics/research/planning after a data-protection agreement** | CSV (`;`); EPSG:2056 | ID_22, ID_23, ID_24 | clean (LABES uses STATPOP only as one input to a distance indicator; the demographic variables are untouched) | F1 | https://www.bfs.admin.ch/bfs/en/home/services/geostat/swiss-federal-statistics-geodata/population-buildings-dwellings-persons/population-housholds-from-2010.html |
| 164 | **STATPOP — residence-duration & prior-residence variables** | BFS GEOSTAT | hectare | National | 2010→present, annual | as STATPOP | CSV; EPSG:2056 | **ID_22 familiarity — DIRECT.** *Anwesenheitsdauer in der Gemeinde* (since birth / <1 y / 1–5 / 6–10 / >10 y) and *Wohnort vor einem Jahr* (same commune / same canton / other canton / abroad) | clean | F1 | https://opendata.swiss/en/dataset/bevolkerungsstatistik-einwohner |
| 165 | STATENT — Structural Business Statistics | BFS GEOSTAT | hectare; establishments geocoded via BUR + GWR | National | 2011→present, **annual** (replaced Betriebszählung) | open download. **Values 1–4 clustered to "4"**; unclustered on justified request after a data-protection agreement | CSV; also WMS/WMTS/API; EPSG:2056 | **ID_24**, **ID_25 (NOGA 2008, 5 levels / 794 activities → Simpson index per hectare)**, ID_28 | clean | F1, X | https://www.bfs.admin.ch/bfs/de/home/dienstleistungen/geostat/geodaten-bundesstatistik/arbeitsstaetten-beschaeftigung/statistik-unternehmensstruktur-statent-ab-2011.html |
| 166 | Betriebszählung (business census) geodata | BFS GEOSTAT | hectare | National | 1995, 1998, 2001, 2005, 2008 | open download | CSV; EPSG:2056 | ID_24 / ID_25 back-series (pairs with STATENT for change) | clean | F1 | https://www.bfs.admin.ch/bfs/de/home/dienstleistungen/geostat/geodaten-bundesstatistik/arbeitsstaetten-beschaeftigung/eidg-betriebszaehlung-1995-2008.html |
| 167 | GWS — Buildings & Dwellings statistics, geodata | BFS GEOSTAT | hectare (~**140 attributes** aggregated from GWR) | National | 2010→present, annual | open download | CSV; EPSG:2056 | ID_21, ID_06, ID_25, ID_29 | clean | F1 | https://www.bfs.admin.ch/bfs/de/home/dienstleistungen/geostat/geodaten-bundesstatistik/gebaeude-wohnungen-haushalte-personen/gebaeude-wohnungen-ab-2010.html |
| 168 | Census 1970 / 1980 / 1990 / 2000 — hectare geodata | BFS GEOSTAT | hectare; buildings geocoded (voluntary 1970/80, **mandatory + complete from 1990**) | National (1990/2000); partial 1970/80 | 1970, 1980, 1990, 2000 | open download; same 1–3→"3" clustering; unclustered on data-protection agreement. 2000: 188,120 persons (2.6%) not geolocatable | CSV; EPSG:2056 | **ID_21** — 250 pop/household + 345–415 building/dwelling attributes (2000); 160 + 229 (1990); ID_23 | clean | F1 | https://www.bfs.admin.ch/bfs/de/home/dienstleistungen/geostat/geodaten-bundesstatistik/gebaeude-wohnungen-haushalte-personen/volks-gebaeude-wohnungszaehlungen-1970-1980-1990-2000.html |
| 169 | Bildungsstand (educational attainment) geodata | BFS GEOSTAT | hectare, **plus USPAT1 and commune** (3 nested resolutions published) | National | 1990, 2000, then **every year from 2017** | open download | CSV; EPSG:2056 | **ID_23** (3-level ISCED: compulsory / upper-sec / tertiary, ages 25–64) | clean | F1 | https://www.bfs.admin.ch/bfs/de/home/dienstleistungen/geostat/geodaten-bundesstatistik/gebaeude-wohnungen-haushalte-personen/bildung.html |
| 170 | **Dienstleistungen für die Bevölkerung – Erreichbarkeit** | BFS GEOSTAT | **per inhabited hectare**: road-network distance to the nearest facility in **35 service categories** | National (all inhabited hectares per STATPOP) | 2011, 2015, 2018, 2021 — triennial | open download | CSV; EPSG:2056 | **ID_28 — DIRECT**; also ID_25, ID_24 | clean — built from STATENT + MAS + ARE ÖV-Güteklassen + museum statistics + swissTLM3D; shares only swissTLM3D with LABES ⇒ low risk | F1 | https://www.bfs.admin.ch/bfs/de/home/dienstleistungen/geostat/geodaten-bundesstatistik/dienstleistungen-bevoelkerung-erreichbarkeit.html |
| 171 | Erreichbarkeit ÖV / MIV (accessibility by PT and road) | ARE (from NPVM) | hectare raster; travel-time + destination potential | National | base year 2017 (NPVM); irregular | open download (BGDI) | raster/vector; EPSG:2056 | ID_28, ID_27, ID_24 | clean provenance; **construct overlaps LABES neu_2 "Abgeschiedenheit"** | F2 | https://data.geo.admin.ch/browser/index.html#/collections/ch.are.erreichbarkeit-oev |
| 172 | Arealstatistik 1972 | BFS | **hectare, wall-to-wall** (map overlay, dominant use, 12 classes) — *not* a sample | National | 1972 only | **withdrawn from download — by e-mail request only.** Terms beyond "contact us" not published; BFS warns against direct comparison with later surveys | unstated (request) | ID_21 (deep baseline) | clean (predates LABES) | F1 | https://www.bfs.admin.ch/bfs/de/home/dienstleistungen/geostat/geodaten-bundesstatistik/boden-nutzung-bedeckung-eignung/abgeleitete-und-andere-daten/arealstatistik-1972.html |

### Tier 5 — 100 m point lattice / 100 m derived grid

| # | dataset | provider | finest geometry | coverage | temporal | access | format + CRS | Rodewald indicator(s) | LABES risk | src | URL |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 173 | Arealstatistik (Land Use Statistics), NOAS04 | BFS | **100 m point lattice, 4.1 million permanent sample points** (not a wall-to-wall raster); 72 land-use + 27 land-cover classes | 1979/85, 1992/97, 2004/09, 2013/18 = **National**; **2020–25 survey = LU, FR, AG, VD, NE, GE, JU only (PARTIAL)** | 4 completed surveys + 1 in progress; ~6-yr cadence | open download | CSV (`;`) — verified header `RELI;E_COORD;N_COORD;GMDE_ID;FJ;…;AS_72;AS_27;AS_17;AS_4;LC_27;LC_6;LU_46;LU_10;LU_4` (~291 MB); also GeoPackage; EPSG:2056 | ID_02, ID_04, ID_07, ID_25, ID_29 | **AMBER — the single heaviest *input* to LABES** (settlement area, agricultural-land change, alpine pastures, sealed area, fragmentation/LWI — 12+ references in `config/labes_indicators.yaml`). Provenance-clean, shared-input contaminated | F1, F2 (**HELD** `geodata/external/arealstatistik/`) | https://opendata.swiss/en/dataset/arealstatistik-aktueller-stand-csv |
| 174 | "Characteristic landscapes" maps | WSL | **100 m grid** | **Partial — 3 cantons only: Zug, Vaud, Graubünden** | published 2026 | report published; **data download location not stated** — request from WSL | raster (CRS not stated) | ID_05, ID_16, ID_17, ID_20 | **RED — explicitly integrates LABES perception data** | R | https://www.wsl.ch/en/news/mapping-switzerlands-characteristic-landscapes/ |

### Tier 6 — Sub-communal polygon

| # | dataset | provider | finest geometry | coverage | temporal | access | format + CRS | Rodewald indicator(s) | LABES risk | src | URL |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 175 | **USPAT / USPAT2 — basic spatial statistical units** | BFS | **USPAT1 ≈ 3,600 polygons** (sub-communal, **stable across commune mergers**); USPAT2 ≈ 750 units of ~10,000 inhabitants | National | irregular; 2024 edition | open download | GeoPackage + Shapefile; WMS/WMTS; EPSG:2056 | **unit-of-analysis candidate** — finer than commune, time-stable, already a publication geometry (Bildungsstand) | clean | F1 | https://opendata.swiss/en/dataset/raumbezogene-statistische-grundeinheiten-uspat-geodaten-geopackage |
| 176 | Infrakommunale statistische Grenzen — city quarters | BFS (City Statistics / ex-Urban Audit) | city-quarter polygons, aligned to swissBOUNDARIES3D + TLM3D lake edges | **Partial — 11 cities** (an older, non-superseded 2006 set covers 17 cities) | 1990/2000 base, 2024 alignment | open download | GeoPackage/Shapefile; EPSG:2056 | ID_23, ID_24, ID_18 in urban cores | clean | F1 | https://www.bfs.admin.ch/bfs/de/home/dienstleistungen/geostat/geodaten-bundesstatistik/raumgliederungen/infrakommunale-grenzen.html |
| 177 | ÖV-Güteklassen (public-transport quality classes) | ARE | polygon class zones from stop category × walking distance (metre-precision boundaries, not gridded) | National | STAC temporal extent 2012-02-02 → 2026-03-18; recalculated from GTFS (last major 2024-06-04) | free download via BGDI/STAC. **Caveat: STAC licence field reads "Proprietary"** — confirm reuse with ARE | vector (SHP/GPKG); EPSG:2056 | ID_28, ID_27, ID_24 | clean provenance; **construct overlaps LABES neu_2 "Abgeschiedenheit"**. *Class count disputed between surveys — see §2.4* | F2, X | https://data.geo.admin.ch/api/stac/v1/collections/ch.are.gueteklassen_oev |
| 178 | NPVM — National Passenger Transport Model 2023 | ARE | **~8,000 traffic zones**; full zone-to-zone travel-time and distance matrices | National | ~5-yearly | **open on Zenodo** | matrices + zone polygons; EPSG:2056 | ID_28 | clean provenance; construct overlaps LABES neu_2 | X | https://zenodo.org/records/15755932 |
| 179 | Statistische Zonen Zürich | Statistik Stadt Zürich | **216 statistical zones** — finest administrative unit in the city (12 Kreise → 34 quarters → 216 zones) | Partial — city of Zürich | stable | open download | SHP/GeoJSON; EPSG:2056 | unit of analysis for ID_22/ID_23/ID_24 | clean | M | https://data.stadt-zuerich.ch/dataset/geo_statistische_zonen |
| 180 | Bevölkerung nach statistischer Zone, Zürich | Statistik Stadt Zürich | 216 statistical zones, annual | Partial — city of Zürich | since 1993 (with origin/religion breakdowns) | open download | CSV | **ID_23**, ID_22, ID_24 | clean | M | https://data.stadt-zuerich.ch/dataset/bev_bestand_jahr_statzone_od3241 |
| 181 | Mietpreiserhebung (MPE) — Mietpreise, Zürich | Statistik Stadt Zürich | **statistical quarter (34)** — finest published; two-layer model + sample, with 95% CIs | Partial — city of Zürich | biennial from 2022 | open download + query tool | CSV (join to quarter polygons) | **ID_23**, ID_29, ID_22 (turnover proxy) | clean | M | https://data.stadt-zuerich.ch/dataset/bau_whg_mpe_mietpreis_raum_zizahl_gn_jahr_od5161 |
| 182 | Grundstückspreise (Median) nach Quartier und Zonenart, Zürich | Statistik Stadt Zürich | statistical quarter × zoning class; three price series incl. price/m² minus insured value ≈ land value | Partial — city of Zürich | since 2009, annual | open download | CSV | **ID_31**, ID_23, ID_29 | clean | M | https://data.stadt-zuerich.ch/dataset/bau_hae_preis_quartier_zonenart_bzo99_seit2009_od5148 |
| 183 | Abstimmungsresultate Stadt Zürich seit 1933 (+ Abstimmungsparolen) | Stadt Zürich | **Wahlkreis / Kreis within the city — sub-communal voting geography**, with matching polygons | Partial — city of Zürich | **1933–present**, every vote | open download | CSV + GeoJSON/Shapefile; EPSG:2056 | **ID_30** | clean | M, R | https://data.stadt-zuerich.ch/dataset/politik_abstimmungen_seit1933 |
| 184 | Abstimmungen Details BS (100345) | Staatskanzlei Basel-Stadt | **per Wahllokal (polling station)** — the finest ballot geography in CH | Partial — Basel-Stadt | all ballots **since 27 Sep 2020** | open download + API | CSV/JSON | **ID_30**, ID_23 | clean | M | https://data.bs.ch/explore/dataset/100345/ |
| 185 | **Bevölkerungsbefragung Stadt Zürich** | Stadt Zürich, Statistik | **Stadtkreis + Stadtquartier (34)**; 200+ attributes | Partial — city of Zürich, ~5,100 resp./wave | 1999–2015 (CATI), **2019, 2021, 2023, 2025** biennial | **fully open, CC0 — no request procedure** | CSV + code list; joinable to open Quartier polygons (EPSG:2056) | **ID_10, ID_14, ID_22, ID_24, ID_25, ID_28, ID_30** | clean | R | https://data.stadt-zuerich.ch/dataset/prd_stez_bevoelkerungsbefragungen_seit2019_od4732 |
| 186 | Bevölkerungsbefragung Stadt Bern | Statistik Stadt Bern | city district level | Partial — city of Bern | 13 waves to 2023 | reports open; **microdata/OGD availability not confirmed** | tabular | ID_10, ID_14, ID_24, ID_28 | clean | R | https://www.bern.ch/politik-und-verwaltung/stadtverwaltung/prd/abteilung-aussenbeziehungen-und-statistik/statistik-stadt-bern/bevolkerungsbefragung |
| 187 | Statistica Urbana Lugano — Dati OGD | Città di Lugano, Servizio di Statistica | **21 quartieri + "comparti" (sub-quarter statistical sections)**; demography, fiscal, economic activity | Partial — city of Lugano | annual, ongoing | open download; GIS packages with Shapefiles for comparti + quartieri | CSV + SHP; EPSG:2056 | **ID_23**, ID_22, ID_24, ID_25 | clean | M | https://statistica.lugano.ch/site/dati-ogd/ |
| 188 | Secteurs statistiques Lausanne | Ville de Lausanne | sub-municipal statistical sector polygons | Partial — city of Lausanne | stable | open download | SHP/GeoJSON; EPSG:2056 | unit of analysis for ID_22/ID_23/ID_24 | clean | M | https://opendata.swiss/fr/dataset/secteurs-statistiques |
| 189 | Quartiergrenzen Zug | Kanton Zug, Geoinformation | Quartier polygon | Partial — canton ZG | rolling | open | SHP/GPKG/GeoJSON, WMS/WFS; EPSG:2056 | unit of analysis | clean | C | https://www.geocat.ch/geonetwork/srv/api/records/693afe10-9457-4955-8c9f-ed1a0eea0c8b?language=eng |
| 190 | Sotomo Gemeindeatlas | Sotomo | **sub-municipal homogeneous statistical micro-zones** (proprietary spatial reference system) | National, all communes | ongoing / commercial product | **commercial; access terms not confirmed** — no open download found | not published | ID_23, ID_24, ID_25, ID_29 | clean | R | https://sotomo.ch/site/angebot/politikstudien-und-evaluation/ |
| 191 | Landscape–renewable-energy preference experiment (Salak et al.) | WSL / EnviDat | respondents assigned to **7 landscape types via ZIP code**; no point coordinates | National online panel, 844 respondents, 12,660 choices | fieldwork Nov 2018 – Mar 2019 | **open, CC BY 4.0** | CSV | **ID_10**, ID_01, ID_04, ID_17, ID_26, ID_29 | clean | R | https://doi.org/10.16904/envidat.206 |

### Tier 7 — Commune

| # | dataset | provider | finest geometry | coverage | temporal | access | format + CRS | Rodewald indicator(s) | LABES risk | src | URL |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 192 | Volksabstimmungen — results at commune level (PX cube `px-x-1703030000_101`) | BFS | commune (also district, canton) | National | **1960 → 2025**, per ballot proposal; updated after each vote | open, PX-Web API-queryable | PX/CSV/JSON-stat; join by BFS commune no. | **ID_30 — DIRECT** (eligible voters, turnout, yes-share per proposal) | clean — the cleanest possible source for ID_30 | F1, R | https://opendata.swiss/en/dataset/volksabstimmungen-ergebnisse-ebene-gemeinde-seit-19606 |
| 193 | Swissvotes | Année Politique Suisse, Uni Bern | commune-level results for every federal vote (+ district, canton), with per-proposal metadata | National, all communes | **1848 – present** | **open download** | Excel/CSV | ID_30, ID_18, ID_31 | clean | R | https://swissvotes.ch/page/dataset |
| 194 | **Gemeindeschreiberbefragung / Nationales Gemeindemonitoring** | A. Ladner (IDHEAP) → ZHAW IVM | **every Swiss municipality (~2,100) — a full census of communes** | National | 1988, 1994, 1998, 2005, 2009, 2017, **2023** | SWISSUbase (2017) + Harvard Dataverse; older waves via Ladner's site | tabular; BFS Gemeinde-ID | **ID_30, ID_31 — the best available direct proxies**, ID_29 | clean | R | https://www.zhaw.ch/de/sml/institute-zentren/ivm/forschung-und-beratung/schweizer-gemeindemonitoring |
| 195 | Bevölkerungsbefragung Kanton ZH — satisfaction with home municipality | Statistisches Amt Kanton Zürich | **per municipality** | Partial — canton Zürich (~160 communes) | 2015, 2019 | **open, opendata.swiss** | CSV; BFS Gemeinde-ID | ID_22, ID_28, ID_30, ID_31 | clean | R | https://opendata.swiss/de/dataset/bevolkerungsbefragung-im-kanton-zurich-zur-zufriedenheit-mit-der-wohngemeinde |
| 196 | Bauinvestitionen / Bauausgaben und Arbeitsvorrat (Baustatistik) | BFS | commune (also Grossregion, canton), by type of work / client / structure | National | annual | open, PX-Web cubes `px-x-0904010000_203/204/205` | PX/CSV/JSON-stat | ID_29 (coarse; **prefer GWR `gstat`**) | clean | F1 | https://opendata.swiss/en/dataset/bauinvestitionen-und-arbeitsvorrat-investitionen-nach-grossregion-kanton-gemeinde-art-der-arbei1 |
| 197 | Direkte Bundessteuer — natural persons, by commune | ESTV (Federal Tax Administration) | commune | National | **1983–2022** (+ Wehrsteuer 1947–82 at canton level) | open download (XLSX per tax year) | XLSX | **ID_23** (income distribution, taxpayers, taxable income) | clean | F1 | https://www.estv.admin.ch/estv/de/home/die-estv/steuerstatistiken-estv/allgemeine-steuerstatistiken/direkte-bundessteuer.html |
| 198 | Leerwohnungszählung (vacant dwellings) / Statistik der Schweizer Städte | BFS | commune (city-level in the Städte series) | National | annual, 1 June reference date | open via stats.swiss (SDMX) and dam-api | SDMX/CSV | ID_29, ID_24 | clean | F1 | https://opendata.swiss/en/dataset/leerwohnungen-nach-zimmerzahl2 |
| 199 | Bauzonenstatistik Schweiz | ARE | commune (aggregated from the harmonised polygons) | National, all communes | 2012, 2017, 2022 | open download | XLSX/PDF + geodata | ID_29 (reserves vs built), ID_31 | AMBER — Bauzonen is a LABES ind8 input | F2 | https://www.are.admin.ch/de/bauzonenstatistik-schweiz |
| 200 | Immobilienpreise im Kanton Zürich (Handänderungsstatistik) | Statistisches Amt Kanton ZH | commune (**built from parcel-level Grundbuch transfer notices — the parcel-level source is NOT public**) | Partial — canton Zürich (162 communes) | annual series | open download | CSV | ID_31, ID_23, ID_29 | clean | M | https://opendata.swiss/de/dataset/immobilienpreise-im-kanton-zurich |
| 201 | IMPI (BFS) + SNB transaction indices + geoda.ch aggregation | BFS / SNB (FPRE, IAZI, Wüest) / geoda.ch | **municipality and PLZ (ZIP)**; SNB/WP indices at 8 market regions | National | quarterly | IMPI + SNB open; geoda.ch freemium; portal asking-price feeds licensed | CSV/API; commune/PLZ codes | ID_29, ID_23 (weak) | clean | X | https://www.geoda.ch/en/data/market/prices |
| 202 | Language regions / commune language shares (ThemaKart + ESRK) | BFS | **commune polygons — the operational Röstigraben / language-boundary geometry** | National | annual boundary updates; shares from census/ESRK | open download | Shapefile/GeoJSON; EPSG:2056 | **ID_18** | clean | R | https://www.bfs.admin.ch/asset/de/23366958 |
| 203 | Generalisierte Gemeindegrenzen + Analyseregionen + commune-boundary time series | BFS | commune / district / canton polygons; K4 and G1 generalisation levels; **time series 1850–2015** (5–20 m accuracy), continued by swissBOUNDARIES3D (±0.5 m) from 2016 | National + FL | any date 1850→present, selectable | open download, date-selectable app | GeoPackage / Shapefile / GeoJSON; EPSG:2056 | joining geometry; **language regions, mountain areas, labour-market regions, agglomerations → ID_18** | clean | F1 | https://www.bfs.admin.ch/bfs/de/home/dienstleistungen/geostat/geodaten-bundesstatistik/raumgliederungen/analyseregionen.html |
| 204 | ESRK — Survey on Language, Religion and Culture | BFS | commune of residence (in microdata); published at language-region/canton | National, ≥10,000 persons | 2014, 2019, **2024**; 5-yearly | published tables open (opendata.swiss); **microdata via BFS research-access contract** | tabular; BFS Gemeinde-ID | ID_18, ID_22, ID_23 | clean | R | https://www.bfs.admin.ch/bfs/de/home/statistiken/bevoelkerung/erhebungen/esrk.html |
| 205 | **LABES / OPS population survey on landscape perception** ("Bevölkerungsbefragung Landschaft") | WSL + BAFU | respondent's municipality of residence; published aggregates by municipality group / landscape type / park | National (~2,800 resp. 2011; larger 2020) | 2011 (LABES 1), 2020/21 (LABES 2); ~10-yr cadence | aggregated indicators published; **microdata by request to WSL (terms not confirmed)** | tabular (BFS Gemeinde-ID) | ID_01, ID_02, ID_04, ID_10, ID_16, ID_17, ID_21, ID_22 | **RED — definitional. Excluded as a proxy for any LABES-influenced indicator** | R | https://www.wsl.ch/en/landscape/landscape-development-and-monitoring/swiss-landscape-monitoring-program-labes/ |
| 206 | LABES 2 indicator dataset (Kienast & Hunziker 2022) | WSL / EnviDat | mixed: municipality for social indicators; hectare/raster for physical | National | 2020/21, with LABES 1 comparison | open download via EnviDat (DOI) | tabular + raster; LV95 | — | **RED** | R | https://www.doi.org/10.16904/envidat.498 |
| 207 | Kienast / Frick / van Strien / Hunziker national survey on visual landscape quality | WSL | municipality of residence | National | 2011 survey | journal article; underlying data = LABES 2011 | tabular | ID_01, ID_02, ID_10 | **RED** | R | https://www.sciencedirect.com/science/article/pii/S0169204620315085 |

### Tier 8 — District, canton, region, or national aggregate only

| # | dataset | provider | finest geometry | coverage | temporal | access | format + CRS | Rodewald indicator(s) | LABES risk | src | URL |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 208 | Eidgenössische Abstimmungsresultate (detailed federal vote results) | BFS | canton + Switzerland (**not** commune-level — use row 192 for communes) | National | **1848 → 2024** | open CSV via dam-api | CSV | ID_30 (long-run context; topic classification per proposal) | clean | F1, R | https://opendata.swiss/en/dataset/eidgenossische-abstimmungsresultate |
| 209 | stats.swiss / STAT-TAB (PX-Web) — general access layer | BFS | finest published unit per cube (commune for many) | National | varies | open; programmatic API (PX-Web + SDMX) | PX / JSON-stat / SDMX / CSV | delivery mechanism for the commune-level rows above | clean | F1 | https://www.pxweb.bfs.admin.ch/ |
| 210 | **STL — Landschaftstypologie Schweiz (38 types)** | ARE + BAFU + BFS | polygon regions (coarse landscape-type units) | National | 2011, stable | open download | SHP/MapInfo; EPSG:2056 | ID_03, ID_16; used as the project's external validation layer | **AMBER** — BAFU/ARE landscape-monitoring family; same institutional landscape-typology lineage. Do not use as a proxy for LABES-derived indicators | F2 (**HELD** `geodata/STL/`) | — |
| 211 | Swiss Household Panel (SHP) | FORS | municipality + postcode as standard; **exact geo-coordinates under special conditions** | National, ~10–12k persons | **1999 – present, annual (27 waves)** | free after SWITCH edu-ID registration + usage contract (SWISSUbase); coordinates = separate restricted agreement | SPSS/Stata/CSV; coordinate version EPSG:2056 | ID_22 (residential duration), ID_23, ID_14, ID_24, ID_28 | clean | R | https://forscenter.ch/projects/swiss-household-panel/ |
| 212 | MOSAiCH / ISSP Switzerland | FORS | canton / language region in the public file; **finer geography not confirmed** | National, ~2,000–4,000 resp. | biennial→annual, 2000–2024 (**2020 wave = Environment module**) | free after registration (SWISSUbase) | SPSS/Stata | ID_10, ID_18, ID_23, ID_30 | clean | R | https://forscenter.ch/projects/mosaich/ |
| 213 | Selects — Swiss Election Study | FORS | **commune number (`sg6`) withheld from the public file**; released on justified request | National | 1971–2023 cumulative + wave files | public file free (SWISSUbase); commune ID = request to dataservice@fors.unil.ch | SPSS/Stata | ID_18, ID_30 | clean | R | https://www.swissubase.ch/en/catalogue/studies/8862/latest/datasets/495/3794/overview |
| 214 | VOTO post-referendum surveys | FORS + ZDA + LINK (Federal Chancellery mandate) | **geographic identifiers not confirmed** | National | 2016–2020, after each federal vote | anonymised data via FORS/SWISSUbase; **terms not confirmed** | tabular | ID_30 | clean | R | https://www.voto.swiss/ |
| 215 | Swiss Environmental Panel | ETH Zurich (ISTP/IB) **on BAFU mandate** | municipality used in sampling; **released granularity not confirmed** | National, ~8–20k resp. | 2018 – present, **2 waves/year**, true panel | waves 1–3 public via SWISSUbase; later waves — contact sep@ethz.ch | tabular | ID_04, ID_09, ID_10, ID_30 | **AMBER** — BAFU-commissioned; environmental attitudes, not landscape monitoring, but same institutional framing | R | https://istp.ethz.ch/research/sep.html |
| 216 | WaMos 3 — sociocultural forest monitoring | WSL + BAFU (+ cantonal oversamples) | national + **10 cantons with representative oversamples** | National; canton-level for 10 cantons (+ separate WaMos FR) | 1997, 2010, **2020** (~10-yr) | report open; **microdata access not confirmed** (contact WSL/BAFU) | tabular | ID_04, ID_09, ID_10, ID_11, ID_14, ID_24, ID_28 | **AMBER** — BAFU environmental-monitoring family (forest, not LABES) | R | https://www.wsl.ch/en/projects/sociocultural-forest-monitoring-wamos3/ |
| 217 | Google COVID-19 Community Mobility Reports (archive) | Google | **canton level for CH** | National by canton | 15 Feb 2020 – 15 Oct 2022, **discontinued**; archive stays public | open CSV | CSV; admin codes, no geometry | ID_24 (historical only) | clean | X | https://www.google.com/covid19/mobility/ |
| 218 | Swiss scenicness transfer model (UZH MSc thesis) | UZH Geography | model predicts scenicness for CH; validated at field sites | National | ~2023 | thesis on ZORA; **model/raster availability not confirmed** | n/a | ID_10 | clean | R | https://www.zora.uzh.ch/id/eprint/252678/ |

### Tier 9 — Access portals, catalogues and discovery tools (no own geometry)

| # | portal | body | scope | access | notes | src |
|---|---|---|---|---|---|---|
| 219 | opendata.swiss | Confederation + cantons/cities | federated catalogue, **16,119 datasets** (measured 2026-08-04) | open; CKAN API | the single discovery entry point; licence per dataset | X, all |
| 220 | awesome-ogd-switzerland | community (R. Kurmann) | maintained index of every Swiss OGD portal, API and geoportal | open | best starting map of the landscape | C |
| 221 | KGK-CGC — Kantonale Geoportale | Conference of Cantonal Geoinformation Offices | canonical list of all 26 cantonal geoportals + FL | open | authoritative index | C |
| 222 | geodienste.ch | KGK-CGC | **harmonised parcel-level data across ~20 cantons in one schema**, with a per-canton access matrix per theme | open / registration / approval per canton | **the single highest-leverage entry point** — converts "26 acquisitions" into one | C, F2 |
| 223 | geo.admin.ch BGDI / STAC API | swisstopo | all federal geodata, STAC-browsable and scriptable | open | the download spine for every federal layer | F2 |
| 224 | GIS-ZH / geo.zh.ch Geodatenshop | Kanton Zürich | >500 geodata products, ~200 meeting OGD criteria | open, free | | C |
| 225 | Geoportal Kanton Bern (geo.apps.be.ch) | Kanton BE, AGI | cantonal geodata download + WMS, published to opendata.swiss | open, free under terms of use | | C |
| 226 | Geoinformation Stadt Bern OGD | Stadt Bern | city geodata | open, free; attribution mandatory; "restrictions possible" | **DISCREPANCY:** the city OGD page exposes only **3 themed bundles**, opendata.swiss lists **163 datasets**, the geoportal advertises **~200 products**. Bulk route for the other ~197 undocumented — direct request needed | M, C |
| 227 | SITG (Système d'information du territoire à Genève) | SITG partner network | **~940 layers, >500 open**; ~50 mirrored on opendata.swiss, full set migrating | open, no registration for open layers | includes **Grand Genève cross-border** coverage | C, M |
| 228 | Ville de Genève open data | Ville de Genève | municipal layer, distinct from SITG | open | | C |
| 229 | ASIT-VD / viageo.ch | État de Vaud + ASIT-VD association | >150 downloadable geoproducts; cantonal guichet >190 layers | open consultation; download via ASIT | **use the cantonal route** — VD requires "Freigabe" on geodienste for AV/NPL | C |
| 230 | Open Data État du Valais (CC GEO) + geo.vs.ch + vsgis.ch | Canton VS | cantonal + communal layers | **open download, CC BY-SA 4.0** (hub); some products by order | | C |
| 231 | SITN Neuchâtel | Canton NE | géoportail + LiDAR portal + RDPPF cadastre | free consultation; **download by order**, link valid 1 month | | C |
| 232 | geo.fr.ch / map.geo.fr.ch + opendata.fr.ch | État de Fribourg | **>400 geodatasets**, ~20 cantonal applications; separate Opendatasoft OGD portal | open, free | | C |
| 233 | Geoportale Ticino / data.geo.ti.ch + Catasto RDPP | Cantone Ticino, UGeo | >100 datasets; altimetry as **Cloud-Optimized GeoTIFF** | **open since 1 Jan 2023** | covers Lugano — the city has no separate geoportal | C, M |
| 234 | geo.gr.ch + katalog.geo.gr.ch | Kanton Graubünden, ALG | cantonal geobasisdata (largest canton by area) | **access level A free**; other levels' terms not confirmed | delivery operated by GeoGR AG | C |
| 235 | Geodatenshop Luzern (daten.geo.lu.ch) | Kanton LU | ~300 geodata products | **registration required, then free**; chargeable AV + restricted data orderable | | C |
| 236 | daten.sg.ch + geoportal.ch/ktsg + metadata.geo.sg.ch | Kanton SG, AREG | cantonal **and municipal** datasets | **fee-exempt since GeoIG-SG (1 June 2019)**; open download/API | reaches below cantonal granularity | C |
| 237 | data.tg.ch + ThurGIS Shop | Kanton TG, Amt für Geoinformation | **user-defined perimeter extraction** | open; custom orders via agi@tg.ch | | C |
| 238 | ag.ch/data + AGIS Geoportal | Kanton AG | **~1,000 datasets**; AV via AGIS Direktdownload | majority free | | C |
| 239 | data.bs.ch | Kanton Basel-Stadt | **351 datasets** (confirmed 2026-08); several near-real-time feeds | fully open, free, Opendatasoft **Explore API v2.1** | **serves Parquet natively**, including geodata. `select` on nested `metas.*` returns HTTP 400 — page with `limit`/`offset` | M, C |
| 240 | data.bl.ch + GeoShop BL | Kanton BL, Amt für Geoinformation | cantonal geodata + tabular | **open, free** | | C |
| 241 | data.sz.ch | Kanton SZ, Amt für Geoinformation | incl. a machine-readable `geodaten` catalogue; AfG OGC services | open | | C |
| 242 | Zug Open Data + ZugMap | Kanton ZG, Geoinformation (+ communes) | cantonal + communal layers | open, direct download or geoservice | | C |
| 243 | Geodaten als OGD, Schaffhausen | Kanton SH, Amt für Geoinformation | all unrestricted geodata; on opendata.swiss since 2021 | **open, free for commercial and non-commercial use** | | C |
| 244 | geo.so.ch | Kanton SO, Amt für Geoinformation | cantonal geoportal | **download terms not confirmed on the portal page**; SO listed "frei erhältlich" for AV/NPL/LWB on geodienste | | C |
| 245 | data.geo.gl.ch | Kanton GL, Fachstelle Geoinformation | **all cantonal geodata products, canton and municipalities**; old GeoShop retired | **open, free, commercial use permitted** | unusually clean bulk story for a small canton | C |
| 246 | geo.ur.ch / LISAG geoportal | Kanton UR | cantonal geodata | **not confirmed** — portal reachable only over an HTTP redirect; terms unverified | | C |
| 247 | gis-daten.ch | GIS Daten AG for **Kantone NW + OW** | shared WebGIS for two cantons, incl. Lärmbelastungskataster NW and Strassenlärm OW | standard thematic maps free; **restricted maps + Geoshop require WebGIS PRO registration** | one access request covers two cantons; both are also approval-gated on geodienste | C |
| 248 | Geoportal AR (geoportal.ch/ktar) | Kanton AR, Amt für Raum und Wald | **>100 maps**, all published as WMS | **geodata and geoservices freely usable** | | C |
| 249 | GEO-Portal AI + Geobasisdaten | Kanton AI, Amt für Geoinformation | cantonal geobasisdata | public via geoportal/WMS; **bulk download terms not confirmed** | | C |
| 250 | GéoPortail Jura + Télégéodata | République et Canton du Jura, SDT | cantonal geodata | **most freely downloadable**; note JU requires approval for AV/LWB on geodienste | | C |
| 251 | data.stadt-zuerich.ch (Open Data Zürich) | Stadt Zürich | the city's full OGD catalogue, mostly **CC0** | fully open + API | source of rows 49–61, 65–66, 95, 122, 129–131, 133, 142, 179–183, 185 | M |
| 252 | daten.stadt.sg.ch (Open Data St. Gallen) | Stadt St. Gallen | Opendatasoft platform with Explore/Cartograph/Chart APIs | fully open + API | | M |
| 253 | Stadt Winterthur OGD | Amt für Stadtentwicklung Winterthur | city datasets | open; **routed through the cantonal ZH portal (datenkatalog.statistik.zh.ch) and synced to opendata.swiss — no standalone city portal**; publishing only since 2024 | | M |
| 254 | SWISSUbase / FORS data service | FORS + SWITCH | Swiss social-science data archive | free after SWITCH edu-ID + usage contract; some studies restricted | gateway for SHP, MOSAiCH, Selects, VOTO, Gemeindemonitoring, Environmental Panel | R |
| 255 | EnviDat | WSL | environmental-research data repository | open, DOI-minted; per-dataset licences | gateway for the Habitat Map, VHM, Salak et al., LABES 2 | F2, R |

### 2.1 Tier counts (reproducible from the `coverage` prefixes above)

| tier | entries | of which National | Partial | Non-CH |
|---|---|---|---|---|
| 1 — object / building / parcel / per-image | 110 | 54 | 54 | 2 |
| 2 — fine raster / point cloud (10 cm – 25 m) | 22 | 13 | 9 | 0 |
| 3 — exact point, sparse sampling | 30 | 9 | 21 | 0 |
| 4 — hectare grid | 10 | 10 | 0 | 0 |
| 5 — 100 m lattice / grid | 2 | 1 | 1 | 0 |
| 6 — sub-communal polygon | 17 | 5 | 12 | 0 |
| 7 — commune | 16 | 14 | 2 | 0 |
| 8 — canton / region / national aggregate | 11 | 11 | 0 | 0 |
| **datasets subtotal** | **218** | **117** | **99** | **2** |
| 9 — portals / catalogues | 37 | — | — | — |
| **total entries** | **255** | | | |

Sub-commune resolution = tiers 1–6 = **191 entries, 88% of the 218 datasets**. Row 173
(Arealstatistik) is counted as National on its four completed survey periods; its 2020–25 round is
7 cantons only. Rows 150–151 (Instagram, Panoramio) are counted as Partial because they are
unavailable/defunct, and are carried in the table only so the "already checked" record is complete.
Two non-CH reference sets (Place Pulse 2.0, Scenic-Or-Not) are retained as transfer-learning sources.

### 2.2 Already held in this repo

`geodata/`: **swissTLM3D 2026** (row 13), **swissBUILDINGS3D 3.0** (12), **GWR** (2, in `geodata/ch/`),
**STL** (210), **LABES 107 GB** (126 — RED, excluded), **Arealstatistik** (173), VIIRS nightlights,
AG agricultural zone boundaries, `switzerland.geojson`.
**swissALTI3D (112) is NOT downloaded** — only the tile-URL list is present and `dem_cache/` is empty.
Everything else in the table is to acquire.

### 2.3 Circularity register (consolidated)

**RED — excluded outright** (5): LABES rasters + 36 indicators (126) · LABES/OPS population survey (205) ·
LABES 2 EnviDat indicator dataset (206) · Kienast et al. 2020 visual-landscape-quality survey (207,
which is LABES 2011 under another name) · WSL "characteristic landscapes" 100 m maps (174).
Also **RED for accessibility/recreation indicators specifically** (2 + 1 sub-layer): SchweizMobil (108)
and the cantonal Wanderweg layers (109), plus the Wanderweg sub-layer of swissTLM3D (13), because
LABES ind35 "Erschliessung Fuss-/Wanderwege" is built from exactly those.

**AMBER — comparator only, never the primary proxy for a LABES-touched indicator** (24):
BLN (105) · Moorlandschaften (106) · Pärke von nationaler Bedeutung (107) · STL (210) ·
cantonal Landschaftsschutz/LEK layers (110) · ISOS (15, as an *expert-aesthetic twin* rather than a
LABES relative) · Arealstatistik NOAS04 (173, LABES's heaviest input) · Bauzonen (7) and
Bauzonenstatistik (199) and Nutzungsplanung (6) and NUPLA BE (68) and ÖREB (4) where the variable is
zoning-derived (LABES neu_20 / ind8) · LWB Nutzungsflächen (9) and Biodiversitätsförderflächen (11)
(LABES neu_12 / ind2a) · Swiss Environmental Panel (215) and WaMos 3 (216) as BAFU-commissioned
instruments · the whole sonROAD18/sonBASE modelled-noise family (64, 65, 66, 81, 82, 83, 93, 130)
*if and only if* a LABES noise/quiet-area indicator is invoked.

**Construct overlap without provenance contamination — usable, must be declared** (5 flagged as
overlap-only in the table: rows 21, 55, 171, 177, 178; plus 4 that carry declarable overlap on top of
another status):
OSM footpath network (21) vs LABES ind35 · ARE ÖV-Güteklassen (177), Erreichbarkeit ÖV/MIV (171) and
NPVM (178) vs LABES neu_2 "Abgeschiedenheit" · swissTLM3D road/rail lines (13) vs LABES ind4 ·
Zürich street lighting (55) vs the LABES VIIRS night-light indicator · Zürich CHM (116) and VHM (115)
vs LABES NDVI-based greening (structurally independent measurement — LiDAR height vs spectral index) ·
BFS Erreichbarkeit 35 categories (170), which shares only swissTLM3D with LABES.

**The clean spine.** GWR/RegBL, STATENT, STATPOP (demographics), Bildungsstand, ESTV tax, referendum
results, Gemeindemonitoring, swissNAMES3D, swissALTI3D / swissSURFACE3D / VHM, the WSL Habitat Map,
Zeitreise / LUBIS / Smapshot, cantonal building inventories, the object cadastres, the measured
sensor networks, OSM, Wikidata, Zefix and Foursquare share **no inputs and no definitions** with LABES.

### 2.4 Disagreements between surveyors, resolved

1. **GWR update cadence.** F1: "refreshed daily (verified `last-modified` = today)". F2: "quarterly
   export". M: the Zürich city mirror is daily. → **Resolved to daily.** F1 verified the HTTP header
   on the actual bulk endpoint; "quarterly" describes the older published extract schedule. Adopt F1.
2. **GWR access wording.** F1 "fully open, no registration, 945 MB ZIP" vs F2 "registration-free CSV
   export" — same fact, different words. F2's "CSV + GeoJSON" refers to the geo.admin WMS/REST layer,
   which is a different endpoint from the bulk `ch.zip`. Both true; the table records both.
3. **Arealstatistik current coverage.** F1 flags that the **2020–25 survey covers only LU, FR, AG, VD,
   NE, GE, JU**; F2 says only "next in production". → **Adopt F1.** Any "current" land-use layer is
   partial-coverage until that survey closes; this is easy to miss and would silently bias a national join.
4. **Arealstatistik circularity severity.** F1 calls it "the highest risk item in this domain"; F2
   calls it "clean itself but LABES's main input". → Same substance. **Resolved to AMBER
   (shared-input):** provenance-clean, but never the primary proxy for a LABES-touched indicator.
5. **ÖV-Güteklassen class count.** F2 says **A–F**; X says **A–D**. → **Unresolved in the surveys.**
   ARE's published method defines the served classes; F2's "F" most likely counts unserved/unclassified
   space. **Verify against the ARE methodology PDF before use.**
6. **ÖV-Güteklassen licence.** F2 flags the STAC licence field reading "Proprietary"; X calls it plainly
   open (geo.admin / opendata.swiss). → **Resolved as: freely downloadable, licence string ambiguous.**
   Confirm with ARE before publishing derived maps. The same ambiguity affects ISOS (15).
7. **Nutzungsplanung per-canton availability.** F2: "some open, some on request — check per canton".
   C: the concrete matrix (free in 20; approval NW/OW/VD; **not available GL, TI**; ZH published
   separately via the ÖREB simplified model). → **Adopt C.**
8. **LWB Nutzungsflächen, Ticino.** C itself flags TI as "listed ambiguously free/registration".
   → Carried as an open caveat; verify on geodienste before planning a TI join.
9. **swissTLM3D circularity.** F2 marks TLM3D "No"; X and C both flag Wanderwege as the LABES ind35
   source. → **F2's blanket "No" is too coarse.** Resolved: TLM3D as a whole is clean, but its
   **Wanderweg sub-layer is RED** for accessibility/recreation indicators and its **road/rail lines are
   AMBER** (LABES ind4 source). Sub-layer-level flagging, not dataset-level.
10. **swissNAMES3D cadence.** F2 "3-year maintenance cycle, one edition/yr"; X "annual update".
    → Reconciled: **annual editions on a 3-year full-maintenance cycle.** Not a conflict.
11. **MZMV sample size.** X: "n ≈ 55,000"; R: "~57k households". → Recorded as **~55–57k households
    (2021)**; the difference is wave definition and whether cantonal boost samples are counted.
12. **SITG arbres isolés.** C: "cantonal, digitized from the 1976 inventory, updated by communes".
    M: "weekly updates, 29 attributes, ~1 m recent vs ~25 m for 1976 records". → **Merge; adopt M's
    specifics.** The accuracy split is operationally critical: filter on `DATE_OBSERVATION` before any
    fine-scale join, or 1970s records will inject ~25 m position error.
13. **Zürich counters.** M and X give "~20–25 cross-sections, 15-min, bikes 2009 / pedestrians 2012";
    C says only "sub-hourly". → Adopt M/X.
14. **Basel counters.** M and X agree on "from 2000, hourly, monthly-corrected"; only M records that
    the **API and web tables expose current + previous year only** and the full history needs the bulk
    CSV. → Adopt M's operational detail; this would otherwise silently truncate a 25-year series.
15. **Bern.** M reports a hard discrepancy for the **city** (3 themed bundles on the OGD page vs 163
    datasets on opendata.swiss vs ~200 products on the geoportal); C describes the **cantonal** AGI
    portal as open and free. → **Not a contradiction — different bodies.** The cantonal route is clean;
    the city bulk route is genuinely undocumented and needs a direct request.
16. **Baumkataster Zürich.** M gives survey accuracy (<1 cm–30 cm) and start year (2001); C gives CC0
    and "continuously updated". → Merged; both correct.
17. **STATPOP/STATENT small-count clustering.** Only F1 reports it (1–3→"3" and 1–4→"4", with
    unclustered data available under a data-protection agreement). → **Carried as a first-class
    caveat:** suppression bites hardest in exactly the sparse rural hectares that matter most for
    landscape work.
18. **ID_22 familiarity.** F1 found the STATPOP residence-duration variables; the project's own
    `v2/design_indicator_proxies.md` still lists ID_22 as TODO with no source. → **Not a surveyor
    disagreement but a correction to the project's design doc.** Update it.
19. **Habitat Map licence.** F2 explicitly could not confirm it. → Verify on EnviDat before publishing
    derived layers. Same for SBB Passagierfrequenz (JS-rendered licence text) and Place Pulse.

### 2.5 Same dataset, different names across surveys

| the thing | names used by the surveyors | note |
|---|---|---|
| GWR / RegBL | "GWR/RegBL" (F1) · "Gebäude- und Wohnungsregister" (F2) · "GWZ" (M, the Zürich city mirror) · housing-stat.ch | one federal register; the Zürich GWZ is a city extract in the same data model, not a separate source |
| STATENT | "STATENT" (F1) · "Structural Business Statistics" (X) · Statistik der Unternehmensstruktur | one product |
| Arealstatistik | "Arealstatistik NOAS04" (F1) · "Swiss Land Use Statistics" (F1) · "Arealstatistik (land use/cover)" (F2) | one product; the 1972 wall-to-wall edition (row 172) is a *different*, non-comparable product |
| Habitat map | "Lebensraumkarte der Schweiz" (F2) · "Habitat Map of Switzerland v1.1" · "TypoCH map" | one product |
| VHM | "Vegetationshöhenmodell NFI" (F2) · "vegetation height model NFI" | one product |
| Referendum results | "Volksabstimmungen Ergebnisse Gemeindeebene" (F1) = "Federal referendum results (official)" (R) | **but Swissvotes (R) is a different compilation** (APS/UniBE, 1848→, with per-proposal metadata) |
| Accessibility | BFS "Dienstleistungen für die Bevölkerung – Erreichbarkeit" (F1, 35 service categories) vs ARE "Erreichbarkeit ÖV/MIV" (F2, NPVM travel time) | **two different products**, easily conflated; the BFS one is the ID_28 workhorse |
| Zoning | ARE "Bauzonen Schweiz harmonisiert" (F2) vs "Nutzungsplanung MGDM 73.1" (F2, C) | **not the same**: Bauzonen is the harmonised *building-zone* subset; Nutzungsplanung is the full zoning incl. agricultural/protection/special zones |
| Noise | BAFU "sonBASE" (F2, 10 m national raster) vs cantonal/city "Lärmbelastungskataster" (C, M, per-façade) | same sonROAD18 model family, different products; the cantonal ones are finer (façade receptor) but partial |
| Zürich tree data | "Baumkataster" (49) vs "Bauminventar" (50) vs "Einzelbäume Kanton ZH" (53) | three different things all reported as "tree data for Zürich" |
| Sub-communal units | USPAT1 (F1, national) · "Infrakommunale statistische Grenzen" (F1, 11 cities) · "Statistische Zonen" (M, Zürich) · "secteurs statistiques" (M, Lausanne) · "comparti" (M, Lugano) · "Quartiergrenzen" (C, Zug) | six different geometries; **only USPAT is national and merger-stable** |
| MZMV | "Mikrozensus Mobilität und Verkehr" (X, R) · MZMV geo version | one product, two access tiers |
| Cadastral survey | "Amtliche Vermessung / AV" (C) · "Mensuration officielle" (C, GE) · "DM.01-AV-CH" | one federal model, 26 cantonal implementations |

---

## 3. Indicator coverage matrix

One row per registered Rodewald indicator. **Best proxy** = the single source recommended as primary;
alternates are named where the primary is restricted or partial. **Access difficulty** uses the §5
groups: **A** open download · **B** registration/API key · **C** formal request/contract ·
**D** commercial · **E** unobtainable.

| ID | indicator | best available proxy | its resolution | coverage | access | **circularity risk** |
|---|---|---|---|---|---|---|
| **ID_01** | Landscape coherence | swissBUILDINGS3D LoD2 volume/roof-form homogeneity within a neighbourhood + GWR `gbauj`/`gklas` mix (age and use heterogeneity per unit); ISOS Baugruppen only as a comparator | building | National | **A** | GWR + BUILDINGS3D **clean**. **ISOS is AMBER** — an expert aesthetic judgment, i.e. an instrument twin for "coherence", not an independent measurement; if used, report it as a second expert opinion, not as ground truth |
| **ID_02** | Complexity / diversity of landscape elements | WSL Habitat Map v1.1 — class entropy in a radius around each frame; + swissTLM3D object-type diversity | **1 m raster** | National | **A** | Habitat Map **clean** (remote sensing). **Arealstatistik-based diversity is AMBER** — it is the direct input to LABES ind2a "Nutzungsvielfalt"; use only as a coarse comparator |
| **ID_03** | Specific topography / geomorphology | swissALTI3D 0.5 m DTM derivatives (slope, curvature, TPI, relief energy, viewshed) + swissNAMES3D landform names | **0.5 m raster** | National | **A** | **clean** |
| **ID_04** | Nature-related elements | VHM 1 m vegetation height + Habitat Map v1.1 1 m; per-tree cadastres (GE canton-wide; ZH/BS/Winterthur/Bern/Lausanne cities) for the fine test; OSM `natural=tree` (1,015,552) as the biased national twin | 1 m raster / individual tree | National (raster); Partial (cadastres) | **A** | **clean.** But **BLN, Moorlandschaften, cantonal Landschaftsschutz = AMBER** (comparators only), and any LABES "naturüberlassene Flächen" variable is **RED**. TWW/Auen/mire/amphibian inventories are **clean** (biological, not landscape-perception, criteria) |
| **ID_05** | Objective rarity | *computed* rarity: national frequency of Habitat Map classes and swissNAMES3D feature-type profiles within a spatial null; TWW/Amphibien/mire inventories for ecological scarcity; Wikidata + OSM heritage density | 1 m raster / object point | National | **A** | the computed route is **clean**. **BLN, Moorlandschaften, STL, WSL characteristic-landscapes are AMBER→RED** — they are *designated* rarity (expert landscape-value judgments), the very thing this indicator should be tested against, not measured with |
| **ID_06** | Scale | swissBUILDINGS3D LoD2 heights and volumes + GWR `gastw`/`garea`/volume; VHM for vegetation-defined enclosure scale; swissSURFACE3D for the 3-D solid angle | building / 1 m | National | **A** | **clean** |
| **ID_07** | Openness / enclosure | swissSURFACE3D LiDAR sky-view factor and viewshed + VHM 1 m + swissBUILDINGS3D; city CHMs (Zürich 50 cm, Geneva 0.5 m MNC) for a fine validation subset | point cloud / 0.5–1 m | National (+ finer partial) | **A** | **clean.** Do **not** substitute the LABES "Abgeschiedenheit" or "Anlagefreiheit" rasters (**RED**) |
| **ID_08** | Atmosphere / ambience | **none** — see §6. Nearest available is a *component stack* (sonBASE noise + PolluMap + urban thermal + lighting geometry), which is by construction not the integrated, non-decomposable felt impression the definition names | — | — | — | n/a — the gap is definitional, not a data-access problem |
| **ID_09** | Environment | sonBASE road + rail noise **10 m** and PolluMap NO₂ **20 m** nationally; Zürich meteoblue **10 m** thermal and the Basel/Zürich sensor networks for the fine test | 10–20 m raster (national); sensor point (partial) | National + Partial | **A** | modelled-noise family is **AMBER** *only if* a LABES noise/quiet-area indicator is invoked. **Basel's measured Leq (row 141) is the clean falsifier** — an actual physical measurement, independent of the whole sonROAD lineage. PolluMap and the thermal models are **clean** |
| **ID_10** | Beauty | Bevölkerungsbefragung Stadt Zürich (CC0, Stadtquartier, 1999–2025) for direct human ratings; Salak et al. choice experiment (CC BY, 844 resp.) nationally; Scenic-Or-Not (GB) as a transfer-label source for a CH scenicness model | Stadtquartier / ZIP-landscape-type / photo point | Partial (ZH), National (panel), Non-CH (GB) | **A** | **the national options are all RED**: LABES/OPS population survey, Kienast et al. 2020, WSL characteristic landscapes. **WaMos 3 and the Swiss Environmental Panel are AMBER** (BAFU-commissioned). This is the indicator most damaged by the constraint |
| **ID_11** | Fascination | OSM `tourism=viewpoint` (4,500) / `attraction` / `artwork`; Wikipedia pageviews per geolocated article (daily since 2015); Flickr + Commons photo density | object point | National | **A** | **clean** — but see §6: these measure *recorded* attention, not undirected attention capture, so the construct distance is large |
| **ID_12** | Mystery / potential for discovery | VHM + swissSURFACE3D occlusion / progressive-reveal geometry; OSM path sinuosity and `trail_visibility` (22,027); Bestockungskarte riparian screening | 1 m raster / path segment | National | **A** | OSM paths carry **construct overlap** with LABES ind35 (declare it). **SchweizMobil/cantonal Wanderwege are RED.** Geometry-derived occlusion is **clean** |
| **ID_13** | Readability / legibility | swissNAMES3D — named-object density, type mix and hierarchy as a Lynchian landmark field; + junction density from swissTLM3D / GE GMO; OSM landmark tags | named object point/line/polygon | National | **A** | **clean** |
| **ID_14** | Safety and comfort | OSM `highway=street_lamp` (70,395) + `amenity=bench` (105,158) nationally; **Zürich per-luminaire lighting with orientation angle + Sitzbankkataster** for the complete fine test; sonBASE noise; BS Schulwegsicherheit | object point | National (OSM, biased); Partial (complete cadastres) | **A** | furniture and lighting **clean**; the noise component is **AMBER** under the sonROAD caveat. Zürich lighting has *conceptual* overlap with the LABES VIIRS night-light indicator but is a different measurement (fixture geometry vs satellite radiance) |
| **ID_15** | Appropriation / perceived publicness | **Zürich Sitzbankkataster** (every bench, model type, CC0) + GE Mobilier urbain + Lausanne bancs publics; OSM bench/shelter/picnic nationally; ÖREB/zoning for *legal* publicness | object point | Partial (3 cities complete); National (OSM, biased) | **A** | furniture **clean**; the zoning/legal-publicness component is **AMBER** (LABES neu_20 upstream) |
| **ID_16** | Distinctiveness / specific character | *computed* non-interchangeability: swissNAMES3D feature-type profile distance to the national distribution + Wikidata/Wikipedia attention + **the project's own s15 localizability field** | named object / h3 cell | National | **A** | computed route **clean**. **BLN, STL, ISOS, WSL characteristic landscapes are AMBER→RED** — all are designated distinctiveness; use as comparators to test against |
| **ID_17** | Authenticity | *measured persistence*: Zeitreise 1844→ structure survival at a location + GWR `gbauj` + Smapshot/LUBIS repeat-view + Ökomorphologie channel naturalness | map raster (~10 m) / building / 6-DoF photo | National | **A** | measured-persistence route **clean**. **ISOS is AMBER** (expert authenticity judgment = instrument twin); cantonal Landschaftsschutz **AMBER** |
| **ID_18** | Cultural identity / meaning | swissNAMES3D toponym language + feature type; **SDS/SADS/AIS/ALAVAL dialect atlases** at ~570 / 452 / 25 survey localities; BFS commune language shares (Röstigraben geometry); KGS + Wikidata | named object / survey locality / commune | National + Partial (dialect atlases) | **A** (some licences unstated) | **clean** |
| **ID_19** | Locally adapted solutions | cantonal building inventories — **Bern (all municipalities since 2010), Vaud (~70,000 buildings since 1974), Zürich Denkmalpflege, Aargau**; OSM `roof:shape` (115,738) + GWR `gklas` as the thin national twin | per building | Partial (4 cantons); National (OSM/GWR, thin) | **A** (AG terms unconfirmed) | **clean** |
| **ID_20** | Cultural heritage elements | cantonal building inventories (BE/VD/ZH/AG) for depth; KGS A-objects (3,400 points) + IVS national and regional/local lines + Wikidata nationally; ISOS where vectorised | per building / object point / line | National (KGS, IVS, Wikidata); Partial (cantonal, ISOS) | **A** (KGS B-objects: **C**, per canton) | KGS, IVS, cantonal inventories **clean**. **ISOS is AMBER** as an expert-judgment twin |
| **ID_21** | Place-referent continuity | GWR `gbauj`/`gabbj` nationally (**already held**) + Zeitreise 1844→ + LUBIS 1926→ + Smapshot 6-DoF; **GE CAD_BATIMENT_HISTO (every building change since 2003)** for the fine test; hectare census 1970–2000 chained to STATPOP/GWS | building / map raster / 6-DoF photo | National + Partial (GE) | **A** | GWR, Zeitreise, LUBIS, Smapshot **clean**. Any Arealstatistik-derived land-use-change variable is **AMBER** (shared input) |
| **ID_22** | Familiarity | **STATPOP `Anwesenheitsdauer in der Gemeinde` + `Wohnort vor einem Jahr`, at hectare, annual, national, open.** Escalation: intervista Footprints (resident vs visitor recurrence), SHP residential duration, Bevölkerungsbefragung ZH | **hectare** | National | **A** (escalations **D**/**C**) | **clean.** LABES uses STATPOP only as one input to a *distance* indicator; the demographic variables are untouched |
| **ID_23** | Social inclusivity | **Swiss-SEP** — a socio-economic index on the 50 nearest households around **every geocoded building** (restricted). Open fallback ladder: Bildungsstand hectare (annual since 2017) → STATPOP composition hectare → ESTV commune income | building-neighbourhood (restricted) / hectare (open) | National | **C** (Swiss-SEP) / **A** (fallbacks) | **clean** |
| **ID_24** | Interactions / activity / vitality | STATENT hectare employment (annual, national) + **opentransportdata Ist-Daten** (realised service per stop × trip × day) + own-corpus photo density and temporal spread; Zürich 15-min counters (2009/2012→) and Basel hourly counters (2000→) for the fine test | hectare / station point | National + Partial (counters) | **A** | **clean** |
| **ID_25** | Mixed uses / practices | **STATENT Simpson index over NOGA** per hectare (794 activities, annual) + GWR `gkat`/`gklas` + Zefix domicile addresses + Foursquare OS Places | hectare / address point | National | **A** | STATENT, GWR, Zefix, Foursquare **clean**. Zoning-derived use-mix is **AMBER** (LABES neu_20) |
| **ID_26** | Functional compatibility | Zürich Sitzbankkataster + Grünflächen + playgrounds + tree-shade geometry (BS laser crown/shadow extent; ZH 50 cm CHM) for the fine test; OSM furniture + playground + shelter tags nationally | object point | Partial (cities); National (OSM, biased) | **A** | **clean** |
| **ID_27** | Crossability / permeability | swissTLM3D path/road network + **OSM `footway` 428,932 / `steps` 66,810 / `sidewalk` 88,894**; GE GMO graph + junctions for the fine test; Wildtierkorridore for ecological permeability | line segment | National | **A** | **SchweizMobil and cantonal Wanderwege are RED** (LABES ind35 source). OSM footpaths are the **provenance-clean substitute** but carry declared construct overlap. swissTLM3D road/rail lines are **AMBER** (LABES ind4 source) |
| **ID_28** | Accessibility to services | **BFS "Dienstleistungen für die Bevölkerung – Erreichbarkeit"** — road-network distance from every inhabited hectare to 35 service categories, 2011/15/18/21. Alternates: ARE ÖV-Güteklassen, NPVM, Foursquare/Zefix POI density | **hectare** | National | **A** | the BFS product is **low risk** (STATENT + ARE + TLM3D inputs only). ÖV-Güteklassen and NPVM carry **construct overlap** with LABES neu_2 "Abgeschiedenheit". Any Wanderweg-based accessibility measure is **RED** |
| **ID_29** | Consistency with the carrying capacity | **GWR `gstat` building-status codes** (*Projektiert · Bewilligt · Im Bau · Abgebrochen*) at building resolution, national, daily. Plus GE CAD_BATIMENT_HISTO + CAD_BATI_PROJET (2003→), Leerwohnungszählung, Inside Airbnb (GE+VD); ZH Baugesuche (2024→ only) | **building** | National + Partial | **A** | GWR **clean**. **Bauzonen/Bauzonenstatistik-derived capacity is AMBER** (LABES ind8 input). Baustatistik at commune level is clean but far coarser — do not default to it |
| **ID_30** | Inclusive / participative governance | **Gemeindeschreiberbefragung / Nationales Gemeindemonitoring** — a full census of all ~2,100 municipalities, 7 waves 1988–2023, covering autonomy, participation and service provision. Spine: BFS commune turnout 1960→ + Swissvotes 1848→. Fine test: Basel per-polling-station results (2020→) + the Basel Vernehmlassungen register; Zürich Wahlkreis 1933→ | commune (national) / polling station (BS) | National + Partial | **A** (Gemeindemonitoring 2017 wave via **B**) | **clean** — and the only credible non-LABES route to this indicator |
| **ID_31** | Institutional resource regime | **ÖREB-Kataster** per-parcel legal extract (national, federally mandated) as the closest direct proxy; **AV parcel-size/count fragmentation** (free in 20 cantons) as the causally independent alternative; Zefix legal form; protected-area polygons. **Ownership itself is blocked** — Grundbuch is single-parcel enquiry only, no bulk extract | parcel | National (ÖREB); 20 cantons (AV bulk) | **A**/**B**/**C** by canton; ownership **E** | **AMBER wherever the variable is zoning-derived** (LABES neu_20 / ind8) — that is the back door through which the LABES construct re-enters. **The parcel-fragmentation and ÖREB legal-extract routes are clean.** BAFU protected-area designations are **AMBER** when framed as landscape value |

---

## 4. Resolution-vs-coverage frontier

**The trade.** The project's corpus is national street-level imagery joined at h3 r6/r7. A
fine-partial proxy covering ZH + BS + GE + VD still overlaps ~10⁵–10⁶ frames — far more than the
autocorrelation-aware n_eff needs — so the real cost of going fine-partial is **not statistical
power, it is external validity**. Those cantons are systematically urban, wealthy, and split
German/French; a result obtained there is a result *about those places* until replicated.

**Decision rule used below.**
- Choose **fine-partial** when the national alternative measures a *different construct* (e.g. hectare
  employment density is not "are there benches"), or when the fine data is the only *physical*
  measurement of an otherwise inferred quantity.
- Choose **coarse-national** when the national product measures the *same* thing at adequate
  resolution for the join unit (h3 r6 ≈ 3 km², r7 ≈ 5 km²) — at which point hectare is already
  over-resolved and going finer buys nothing.
- Choose **both, as a two-stage design** when a fine-partial source can *calibrate or validate* a
  national one. This is the strongest pattern and is recommended for 9 of the 31 indicators.

**Mandatory reporting rule for every fine-partial result:** state the canton/city set, and replicate
across at least two places that differ in language region and urban character (the natural pairs are
ZH↔GE, BS↔VD, and ZH-city↔canton-ZH-rural). A fine-partial finding that does not replicate across
that pair is reported as place-specific, not as a Swiss finding.

| ID | fine-partial option (what / where) | coarse-national option | **recommendation** | reasoning |
|---|---|---|---|---|
| ID_01 | ISOS Baugruppen/Umgebungszonen where vectorised; Zürich LoD2 + historic year-end states | swissBUILDINGS3D + GWR nationally | **coarse-national** | The national 3-D + register stack already resolves individual buildings. ISOS adds an expert verdict, not resolution — and it is AMBER. Nothing is gained by going partial. |
| ID_02 | 0.5 m city CHMs; 1 m cantonal LiDAR | Habitat Map 1 m + TLM3D, national | **coarse-national** | The national layer *is* 1 m. Partial data would only re-measure the same thing in fewer places. |
| ID_03 | new-generation swissSURFACE3D (SZ, parts AI/AR/GL/SG, FL) | swissALTI3D 0.5 m, national | **coarse-national** | 0.5 m DTM is already far below any plausible perceptual scale. Reserve the new-generation LiDAR as a sensitivity check on 3-D metrics only. |
| ID_04 | per-tree cadastres: **GE canton-wide (all non-forest trees, 1976→)**, ZH/BS/Winterthur/Bern/Lausanne cities | VHM + Habitat Map 1 m, national | **both — national primary, GE as validator** | The rasters are national and clean, but they cannot distinguish a planted street tree from a self-seeded one. Geneva's cantonal inventory (species, crown, vitality, development stage) is the only source that can *calibrate* what the raster is seeing. |
| ID_05 | TWW/mire/amphibian inventories are already national | computed rarity over Habitat Map + swissNAMES3D | **coarse-national** | Rarity is a *national-distribution* statistic by definition; you cannot compute it from a partial frame. Going partial is not merely worse, it is invalid. |
| ID_06 | Zürich/Geneva LoD2 + façade models | swissBUILDINGS3D + GWR `gastw`/`garea` | **coarse-national** | Same construct, same resolution, full coverage. |
| ID_07 | Zürich 50 cm CHM; Geneva 0.5 m MNC; new-gen LiDAR cantons | swissSURFACE3D + VHM 1 m, national | **coarse-national, with a fine sensitivity check** | The national point cloud supports true sky-view-factor computation. Use one city CHM to verify that the national VHM does not systematically under-read urban canopy. |
| ID_08 | — | — | **neither — declared gap** | See §6. |
| ID_09 | **Basel's measured Leq + ~150-point temperature network; Zürich 10 m thermal + LoRa network** | sonBASE 10 m noise + PolluMap 20 m NO₂, national | **both — national primary, Basel as the falsifier** | This is the single most important two-stage design in the plan. Every national noise layer is sonROAD-modelled and therefore AMBER; Basel's measured Leq is the only physical sound measurement in Switzerland that is open. Use it to test whether the modelled field and the measured field agree where both exist. If they diverge, the national result is a model artefact and must be reported as such. |
| ID_10 | **Bevölkerungsbefragung Stadt Zürich (CC0, quarter, 1999–2025, 200+ attributes)** | Salak et al. national panel (ZIP → 7 landscape types); a Scenic-Or-Not transfer model | **fine-partial (Zürich) as the anchor, national panel as the coarse check** | The RED exclusions remove every national perception survey. Zürich's is open, repeated, biennial, and at Stadtquartier level — the only Swiss human-rating series available without negotiation. Its urban-only character is a real limitation and must be stated, but a coarse national proxy would be either LABES-derived (invalid) or a transfer model trained on British photographs (unvalidated for CH). Anchor fine, then test transfer. |
| ID_11 | PPGIS 449-respondent point set (request) | OSM viewpoints + Wikipedia pageviews + photo density, national | **coarse-national** | The fine option is 449 points nationally — too sparse to be "fine" in any useful sense. Take the national attention proxies and be explicit about the construct distance (§6). |
| ID_12 | Zürich/Geneva sub-metre canopy for occlusion modelling | VHM + LiDAR occlusion + OSM path sinuosity, national | **coarse-national** | Occlusion geometry is computable nationally at 1 m; there is no human-rated mystery data anywhere in CH at any resolution, so the partial route buys no ground truth. |
| ID_13 | — (no finer landmark source exists) | swissNAMES3D, national | **coarse-national** | 490,000 named objects is already object-level and national. Nothing partial improves on it. |
| ID_14 | **Zürich per-luminaire lighting (weekly, with orientation) + complete bench cadastre; BS Schulwegsicherheit** | OSM street lamps (70,395) + benches (105,158), national but contributor-biased | **both — fine-partial primary, OSM national as the extrapolation test** | The OSM bias is the problem: sparse rural coverage would be read as "no street lighting" rather than "not mapped". Use Zürich (complete) to estimate the OSM completeness function, then decide whether the national layer is usable at all. This is a measurement-validity question, not a preference. |
| ID_15 | **Zürich Sitzbankkataster; Geneva Mobilier urbain; Lausanne bancs publics** | OSM `amenity=bench` etc., national | **fine-partial** | Appropriation is an object-scale construct — the presence, type and arrangement of seating. There is no national dataset that measures it; OSM is a volunteer sample whose density tracks contributor enthusiasm, not seating provision. Test in the three cities where the cadastre is complete, and report it as an urban finding. |
| ID_16 | — | swissNAMES3D profile + own localizability field, national | **coarse-national** | Distinctiveness, like rarity, is defined *relative to everywhere else*; it requires the full frame. |
| ID_17 | GE CAD_BATIMENT_HISTO (2003→); cantonal architectural inventories | Zeitreise 1844→ + GWR `gbauj` + LUBIS, national | **coarse-national** | The historical map and photograph series are national and reach back 150 years — far deeper than any cantonal record. The cantonal inventories add expert judgment, not temporal or spatial reach. |
| ID_18 | **SDS ~570 localities, SADS, AIS (TI/GR), ALAVAL 25 points in Valais** | swissNAMES3D toponym language + BFS commune language shares, national | **both — national primary, dialect atlases as the depth probe** | Commune language share is a coarse binary-ish variable that flattens the actual cultural gradient; the dialect atlases resolve it at ~570 points but only in the German-speaking area (ALAVAL covers 80 × 80 km of Valais). Use toponymy nationally, and use the atlases to test whether the visual structure tracks the *fine* dialect boundaries or only the Röstigraben. |
| ID_19 | **Bern (all municipalities since 2010), Vaud (~70,000 buildings since 1974), Zürich, Aargau** | OSM `roof:shape` + GWR `gklas`, national but thin | **fine-partial** | "Locally adapted, non-standardised solutions" is exactly what a per-building expert description records and exactly what a national register does not. BE + VD is a genuinely strong pair — one German, one French, both covering whole cantons including rural areas, so the usual urban bias is largely avoided here. |
| ID_20 | cantonal inventories (BE/VD/ZH/AG); ISOS where vectorised | KGS A-objects (3,400) + IVS lines + Wikidata, national | **both — national primary, cantonal for density calibration** | KGS + IVS + Wikidata give national heritage geometry but a thin, threshold-driven sample (national significance only). The cantonal inventories are two orders of magnitude denser. Use the national layer for the main test and the cantonal ones to show what the national threshold is discarding. |
| ID_21 | **GE CAD_BATIMENT_HISTO — every building change since Dec 2003** | GWR `gbauj`/`gabbj` + Zeitreise 1844→ + LUBIS 1926→, national | **coarse-national** (unusually, the national option is also the finer one in time) | The national route reaches 150 years back; Geneva's reaches 23. Use GE only to validate that GWR's demolition field is complete, which is its real weakness. |
| ID_22 | intervista Footprints (resident vs visitor, commercial); SHP with restricted coordinates | **STATPOP residence duration + prior residence, hectare, annual, national, open** | **coarse-national** | The national option is at hectare, annual, open, and measures the construct almost directly. There is no reason to pay for or negotiate a finer one. Escalate to intervista only if the *visitor* side of familiarity becomes essential. |
| ID_23 | **Swiss-SEP — 50-household neighbourhoods around every building** (restricted); Zürich 216 statistical zones | Bildungsstand hectare (open, annual) + STATPOP + ESTV commune | **both — start coarse-national, escalate to Swiss-SEP** | Bildungsstand at hectare is open and available today; Swiss-SEP is finer and better but needs a project application with months of latency. Start the application now, run on Bildungsstand meanwhile, and treat Swiss-SEP as the confirmatory pass. |
| ID_24 | **Zürich 15-min counters (bikes 2009→, peds 2012→); Basel hourly (2000→)** | STATENT hectare + opentransportdata Ist-Daten, national | **both — national primary, counters as ground truth** | STATENT measures *capacity for* activity (employment); the counters measure activity itself. The correct design is to use the counters to establish how well the national proxy tracks observed footfall, then apply the national proxy with a stated error. Zürich's 15-minute resolution also lets you check whether the corpus's own photo-density signal is a vitality signal or a capture artefact. |
| ID_25 | Lugano comparti; Zürich statistical zones | STATENT NOGA Simpson per hectare, national | **coarse-national** | Hectare NOGA mix is finer than the join unit and covers everything. Partial city data adds nothing. |
| ID_26 | **Zürich (benches + green space + playgrounds + 50 cm CHM shade); Basel (laser-surveyed crown/shadow extent)** | OSM furniture tags, national | **fine-partial** | Functional compatibility is about whether the physical configuration *affords* staying — shade, seating, shelter, space. Basel's laser-measured crown and shadow extent is the only dataset in Switzerland that measures shade as an object property. Nothing national approaches it. |
| ID_27 | GE GMO graph with junctions; Zürich Fuss-/Velowegnetz | swissTLM3D + OSM footway/steps/sidewalk, national | **coarse-national** | The OSM footpath network is national and dense (428,932 segments); the cantonal graphs are structurally similar. Use GE's junction layer only if a formal permeability metric needs explicit node degree. |
| ID_28 | FPRE / Wüest 25 m grids (commercial) | **BFS Erreichbarkeit — 35 service categories per inhabited hectare** | **coarse-national** | The BFS product is hectare, national, open, four time points, and causally clean. The 25 m commercial grids are 16× finer but cost money, come with opaque methodology, and resolve below the join unit anyway. |
| ID_29 | GE CAD_BATIMENT_HISTO + CAD_BATI_PROJET (2003→); ZH Baugesuche (2024→, ~1 yr retention) | **GWR `gstat` building-status, national, daily** | **coarse-national** | `gstat` gives permitted / under construction / demolished at building resolution nationwide. Geneva's history layer is richer per-building but 23 years and one canton; Zürich's permit feed has no history at all. Use GE as a completeness check on `gstat`. |
| ID_30 | **Basel per-polling-station results (2020→) + Vernehmlassungen register; Zürich Wahlkreis 1933→** | Gemeindemonitoring (all ~2,100 communes, 1988–2023) + BFS turnout 1960→ + Swissvotes 1848→ | **coarse-national** | Governance is genuinely a communal-institution property — the commune *is* the unit at which participation is organised in Switzerland, so commune resolution is not a compromise here, it is the correct unit. Use Basel's polling-station data only to check whether within-commune turnout variation is large enough to matter. |
| ID_31 | AV parcel geometry (free in 20 cantons); ÖREB bulk where a canton publishes it | ÖREB legal extract (national via M2M) + Bauzonen | **fine-partial** | The national ÖREB layer is queryable per parcel but not bulk-downloadable everywhere; the AV parcel geometry *is* bulk-downloadable in 20 cantons and supports the causally clean fragmentation measure. Take the 20-canton AV route and treat the 6 approval cantons as a coverage caveat — that is still 77% of cantons and near-national. Ownership itself stays out of reach. |

**Summary of the frontier.** 18 indicators are best served **coarse-national**, 4 **fine-partial**
(ID_15, ID_19, ID_26, ID_31), 8 by an explicit **two-stage design** (ID_04, ID_09, ID_10, ID_14,
ID_18, ID_20, ID_23, ID_24), and 1 has no route at all (ID_08). The important pattern: the cases where
fine-partial wins are all cases where the *national data measures something else* — furniture,
craftsmanship, affordance, parcel structure — not cases where the national data is merely coarser.

---

## 5. Acquisition plan

### Group A — open download, no registration (≈150 entries)

Everything on geo.admin/BGDI-STAC, opendata.swiss, geodienste.ch (the 20 free cantons), the
Opendatasoft cantonal portals (BS, BL, SG, TG, SZ, FR), data.stadt-zuerich.ch, SITG, Geofabrik,
EnviDat, Wikidata/Wikimedia, Foursquare, Overture, Zefix, opentransportdata.swiss, the BFS PX-Web
cubes and the BFS GEOSTAT hectare products.

- **Build once:** a single fetcher with five adapters — BGDI/STAC, CKAN (opendata.swiss),
  geodienste.ch, Opendatasoft Explore v2.1, and plain HTTPS (Geofabrik, `public.madd.bfs.admin.ch`).
  **≈3–5 person-days.** Note the Basel quirk: `select` on nested `metas.*` returns HTTP 400 — page
  with `limit`/`offset` and parse full records.
- **Run + QC:** **≈2–3 person-days** supervised.
- **Storage plan — this is the binding constraint, not effort.** Take whole: GWR (945 MB), OSM
  (541 MB), swissTLM3D/BUILDINGS3D/NAMES3D, all BFS hectare CSVs, Arealstatistik (~291 MB),
  BAFU inventories, sonBASE (a few GB), Habitat Map (~10–30 GB) — **≈25–40 GB total**.
  Do **not** take nationally: swissSURFACE3D (tens of TB), swissIMAGE 10 cm (multi-TB),
  swissALTI3D 0.5 m (hundreds of GB). For those, **clip to a buffer around the corpus frames** or
  take the 2 m / 10 m derivative level. The swissALTI3D tile-URL list already in the repo is the
  right input to a clipped fetch.
- **Sequence:** GWR + STATPOP/STATENT/Bildungsstand/Erreichbarkeit + swissNAMES3D first — they are
  small, clean, and close ID_22/ID_23/ID_24/ID_25/ID_28/ID_29 immediately.

### Group B — registration, account or API key (≈10 entries)

Geodatenshop Luzern; geodienste registration (NE); Flickr API key; Mapillary token; some
opentransportdata endpoints; ETH E-Pics API key; gis-daten.ch WebGIS PRO (covers NW **and** OW);
SWISSUbase (SWITCH edu-ID + usage contract → SHP, MOSAiCH, Selects, VOTO, Gemeindemonitoring 2017,
Environmental Panel waves 1–3).

- **Effort ≈2–4 person-days**, mostly waiting. SWISSUbase is the highest-value item here
  (it unlocks the whole FORS/ZHAW social-science tier including Gemeindemonitoring for ID_30/ID_31).

### Group C — formal request, contract or data-protection agreement (≈20 entries)

Ordered by **start-now priority**, because latency dominates:

1. **Swiss National Cohort / Swiss-SEP** (project application + DTA) — ID_23. Longest latency; start first.
2. **BFS unclustered hectare data** (STATPOP + STATENT, data-protection agreement) — removes the
   1–3→"3" and 1–4→"4" suppression that bites hardest in sparse rural hectares.
3. **MZMV georeferenced microdata** — ID_22/ID_24/ID_28; free for qualifying research.
4. **geodienste "Freigabe" cantons** (JU, LU, NE, NW, OW, VD) for AV and Nutzungsplanung.
5. **KGS B-objects** — per canton, ~10,000 objects.
6. **ESRK microdata** (BFS research-access contract) — ID_18/ID_22/ID_23.
7. **Selects commune identifier** (dataservice@fors.unil.ch).
8. **Arealstatistik 1972** — e-mail request; the only wall-to-wall hectare land-use snapshot of
   pre-boom Switzerland.
9. **swissIMAGE pre-2017** — e-mail order to geodata@swisstopo.ch.
10. **Bern city bulk geodata** (the ~197 undocumented products), **AG Bauinventar** machine-readable
    form, **Arbres remarquables VD** bulk, **PPGIS point data** (authors), **Zürich parcel-level
    transfer prices** (Statistisches Amt — grant uncertain).
11. **Licence confirmations, not data:** ARE (ÖV-Güteklassen STAC "Proprietary"), BAK
    (isos@bak.admin.ch), EnviDat (Habitat Map), SBB (JS-rendered licence).
12. **WSL LABES microdata / characteristic-landscapes rasters — do not request.** RED; requesting
    them would only create a temptation.

- **Effort ≈8–12 person-days of drafting and follow-up, spread over a quarter**; latency 2–12 weeks
  each. Draft items 1–3 in the first week.

### Group D — commercial licence (7 entries)

FPRE Mikro-Lageratings (25 m), Wüest Partner (25 m), Swisscom Mobility Insights, intervista
Footprints, Sotomo Gemeindeatlas, localsearch/search.ch, TripAdvisor.
**Google Places is functionally excluded regardless of budget** — caching beyond 30 days is
prohibited, so it cannot be a research layer.

- **Recommendation: skip unless separately funded.** The open route already covers ID_28 and ID_14 at
  hectare, which is below the h3 join unit; the 25 m grids buy resolution the analysis cannot use.
  The one defensible purchase is **intervista Footprints**, and only if the *visitor-vs-resident*
  half of ID_22 becomes central — STATPOP already covers the resident half.
- **Effort:** procurement, not engineering. Budget and legal review, not person-days of work.

### Group E — likely refused or unobtainable (5 entries)

- **Grundbuch bulk ownership** — single-parcel enquiry only; no bulk extract exists; ZH's online
  register has documented misuse problems. **Report as a hard constraint on ID_31, not a TODO.**
  Use AV parcel fragmentation instead.
- **Instagram location data** — endpoints removed 2018/2020.
- **Panoramio** — shut down November 2016.
- **Strava Metro** — free for academics but by annual cohort; the **2026 window is closed**. Apply for
  2027 if segment-level activity counts matter; do not plan around it.
- **Event / public-space-use permits** — Zürich processes >1,300 event applications a year and no
  Swiss portal publishes them as a dataset. Expect a formal request with low success odds; use
  pedestrian counters plus own-corpus photo density instead.

### Total

**≈15–25 person-days of engineering** across groups A and B, plus **≈8–12 person-days of
correspondence** for group C spread over a quarter, plus a storage decision (clip the fine rasters;
do not mirror swissSURFACE3D or swissIMAGE nationally). Groups A and B alone close 24 of the 31
indicators at a usable resolution.

---

## 6. Gaps — indicators with no adequate proxy

Stated plainly, because a null here is a registered finding and not a failure.

**ID_08 Atmosphere / ambience — NO adequate proxy at any resolution.** This is the only indicator with
no candidate at all. Its own definition rules out the available route: it is "the overall sensory and
affective experience… that *cannot be identified by vision (or other senses) alone*", arising from the
*interaction* of sensory, spatial and social qualities. A component stack (sonBASE noise + PolluMap +
10 m thermal + luminaire geometry) measures the components the definition says the construct is not
reducible to. **Recommendation: do not proxy it.** Leave it to the parallel human-coding study, where
participant statements can carry it directly, and report the absence.

**ID_11 Fascination — proxies exist but measure the wrong thing.** OSM viewpoints, Wikipedia
pageviews and photo density all measure *recorded, directed* attention — someone chose to tag,
click or photograph. The Kaplan construct is *undirected* attention capture and attentional
restoration. The proxy is usable only with an explicit statement that it is an attention-*artefact*
density, not fascination. No Swiss dataset measures the construct.

**ID_12 Mystery — no human-rated data anywhere in Switzerland, at any resolution.** Only geometric
surrogates (occlusion, path sinuosity, progressive reveal) are available. They are computable
nationally at 1 m and are defensible as *geometric affordances for* mystery, never as mystery.

**ID_17 Authenticity — no independent proxy.** Every candidate is either an expert judgment (ISOS,
cantonal inventories — AMBER instrument twins) or mere age (GWR `gbauj`), and age is not
authenticity. The measured-persistence route (Zeitreise, LUBIS, Smapshot) measures *continuity of
form*, which is ID_21's construct, not perceived genuineness. **Report as a construct without an
independent measurement in CH.**

**ID_15 Appropriation — nationally absent.** Complete object-level data exists in exactly three cities
(Zürich, Geneva, Lausanne). OSM covers the country but is a volunteer sample whose density tracks
contributor activity, not seating provision; using it nationally would systematically read rural
Switzerland as unfurnished. Testable finely in three cities; **not testable nationally.**

**ID_19 Locally adapted solutions — no national proxy.** Four cantonal inventories (BE, VD, ZH, AG)
carry the construct; OSM `roof:shape` and GWR `gklas` are thin surrogates that capture typology, not
adaptation or craftsmanship. **Fine-partial only.**

**ID_26 Functional compatibility — nationally absent, same shape as ID_15.** Shade, seating, shelter
and usable space are measured as object properties only in Zürich and Basel. Basel's laser-surveyed
crown and shadow extent has no national equivalent.

**ID_30 — direct participation records essentially do not exist.** Turnout and Gemeindemonitoring are
strong *institutional* proxies, but the only machine-readable record of an actual participation
*process* found anywhere in Switzerland is Basel's Vernehmlassungen register (row 154). Consultation,
co-design and public-engagement processes are not published as data by any other canton or city.

**ID_31 — ownership is structurally unobtainable.** The Grundbuch is "public" only as single-parcel
enquiries without proof of interest; there is no bulk owner extract at any price. Parcel
*fragmentation* from AV is the causally independent substitute and is genuinely good, but the
ownership-identity half of the institutional-resource-regime construct cannot be measured in
Switzerland. Report as a constraint, not a TODO.

**Two structural gaps that cut across indicators.**
1. **No national perception survey is usable.** Every one that exists (LABES/OPS, Kienast 2020, WSL
   characteristic landscapes) is RED, and the BAFU-commissioned ones (WaMos 3, Swiss Environmental
   Panel) are AMBER. The entire human-rating evidence base for ID_10 and its neighbours reduces to one
   city (Zürich, CC0), one national choice experiment (Salak et al.), and a British transfer set.
   This is the largest consequence of the circularity constraint and should be stated prominently in
   any write-up.
2. **No national footfall.** Continuous pedestrian counts exist only in Zürich (15-min, 2009/2012→),
   Basel (hourly, 2000→) and a patchwork of ~20 other cantonal/municipal series. ID_24 at national
   scale must run on employment density and realised transit service, with the counters used to
   quantify how far that is from observed activity.
