> **ARCHIVED 2026-09-02** — superseded; kept for the record, NOT a live document. Current state: [`v2/README.md`](../README.md) · decisions: [`v2/DECISIONS.md`](../DECISIONS.md) · future work: [`v2/FUTURE_WORK.md`](../FUTURE_WORK.md).

# Proxy-data acquisition report

Generated 2026-08-04T15:10:10+00:00 by `scripts/archive_ingestion/acquire_proxies.py` from the registered
manifest `config/proxy_acquisition_manifest.yaml` (version 1, compiled 2026-08-04).

Destination volume: `/media/jubooz/DISK_2/proxy_data` — ledger `/media/jubooz/DISK_2/proxy_data/_acquisition_ledger.json`.

Sources of record: `v2/swiss_spatial_data_inventory.md` (§2 rows, §3 coverage matrix, §5 acquisition groups) and `v2/indicator_derivation_plan.md` (§1 image routes, §2 proxy-only).

## 1. Headline

- **Tier 1 acquired: 33 / 33 datasets**, 4.5 GB on disk.
- Tier 1 failed: 0. Tier 1 other (not run / dry run): 0.
- Tier 2 (very large national rasters) recorded and sized, **not downloaded**: 7.
- Tier 3 (needs a request, or unobtainable): 8.

### 1.1 Indicator coverage from the acquired tier-1 set

Counts only datasets that are **on disk now**. An indicator with 0 here is not necessarily un-proxied — it may be image-route-primary (`v2/indicator_derivation_plan.md` §1), tier 2, or blocked (§4 below).

| indicator | acquired proxies |
|---|---|
| ID_01 | `gwr_regbl_bulk` |
| ID_02 | `ge_arbres_isoles`, `osm_switzerland`, `zh_bauminventar` |
| ID_03 | `swissnames3d` |
| ID_04 | `ge_arbres_isoles`, `osm_switzerland`, `zh_bauminventar`, `zh_baumkataster`, `zh_gruenflaechen` |
| ID_05 | `kgs_inventar`, `wikidata_ch_geo_entities` |
| ID_06 | `ge_cad_batiment_horsol`, `geodienste_service_matrix`, `gwr_regbl_bulk` |
| ID_07 | `ge_arbres_isoles`, `zh_bauminventar`, `zh_baumkataster` |
| ID_08 | `zh_oeffentliche_beleuchtung` |
| ID_09 | `bs_schallpegel_measured`, `zh_baumkataster`, `zh_oeffentliche_beleuchtung` |
| ID_10 | `ge_arbres_isoles`, `zh_bevoelkerungsbefragung` |
| ID_11 | `osm_switzerland`, `wikidata_ch_geo_entities` |
| ID_12 | `osm_switzerland` |
| ID_13 | `osm_switzerland`, `swissnames3d` |
| ID_14 | `bs_schallpegel_measured`, `ge_mobilier_urbain`, `osm_switzerland`, `zh_bevoelkerungsbefragung`, `zh_oeffentliche_beleuchtung`, `zh_sitzbankkataster` |
| ID_15 | `ge_mobilier_urbain`, `osm_switzerland`, `zh_sitzbankkataster` |
| ID_16 | `swissnames3d`, `wikidata_ch_geo_entities` |
| ID_17 | **—** |
| ID_18 | `bfs_gemeindegrenzen`, `gwr_regbl_bulk`, `kgs_inventar`, `swissnames3d`, `swissvotes`, `wikidata_ch_geo_entities` |
| ID_19 | `gwr_regbl_bulk`, `osm_switzerland` |
| ID_20 | `ge_cad_batiment_horsol`, `ivs_nat`, `ivs_reg_loc`, `kgs_inventar`, `wikidata_ch_geo_entities` |
| ID_21 | `ge_arbres_isoles`, `ge_cad_bati_projet`, `ge_cad_batiment_histo`, `ge_cad_batiment_horsol`, `gwr_regbl_bulk`, `ivs_nat`, `ivs_reg_loc`, `swissnames3d` |
| ID_22 | `statpop_hectare`, `zh_bevoelkerungsbefragung` |
| ID_23 | `bfs_bildungsstand_hectare`, `statpop_hectare` |
| ID_24 | `bfs_erreichbarkeit`, `osm_switzerland`, `statent_hectare`, `statpop_hectare`, `zh_bevoelkerungsbefragung`, `zh_sitzbankkataster`, `zh_spielplaetze` |
| ID_25 | `bfs_erreichbarkeit`, `gwr_regbl_bulk`, `oereb_access_points`, `osm_switzerland`, `statent_hectare`, `zh_bevoelkerungsbefragung` |
| ID_26 | `ge_mobilier_urbain`, `osm_switzerland`, `zh_baumkataster`, `zh_gruenflaechen`, `zh_sitzbankkataster`, `zh_spielplaetze` |
| ID_27 | `ge_gmo_carrefour`, `geodienste_service_matrix`, `ivs_nat`, `ivs_reg_loc`, `osm_switzerland` |
| ID_28 | `bfs_erreichbarkeit`, `bfs_erreichbarkeit_2018`, `ge_gmo_carrefour`, `osm_switzerland`, `statent_hectare`, `zh_bevoelkerungsbefragung`, `zh_gruenflaechen`, `zh_spielplaetze` |
| ID_29 | `ge_cad_bati_projet`, `ge_cad_batiment_histo`, `geodienste_service_matrix`, `gwr_regbl_bulk`, `oereb_access_points` |
| ID_30 | `bfs_gemeindegrenzen`, `bfs_referendum_commune`, `swissvotes`, `zh_abstimmungen_seit1933`, `zh_bevoelkerungsbefragung` |
| ID_31 | `geodienste_service_matrix`, `oereb_access_points`, `swissvotes` |

**30 of 31 indicators now have at least one acquired proxy on disk.** Without one: ID_17.

## 2. Tier 1 — open download, fetched now

| dataset | status | files | size | indicators served | LABES | licence |
|---|---|---|---|---|---|---|
| `bfs_bildungsstand_hectare` — Bildungsstand (educational attainment) — hectare / USPAT / commune | **OK** | 3 | 6.3 MB | ID_23 | clean | BFS GEOSTAT open download (swisstopo BGDI distribution). |
| `bfs_erreichbarkeit` — BFS "Dienstleistungen für die Bevölkerung – Erreichbarkeit" (35 service categories per inhabited hectare) | **OK** | 3 | 464.8 MB | ID_28, ID_24, ID_25 | clean | BFS GEOSTAT open download (opendata.swiss OPEN). |
| `bfs_erreichbarkeit_2018` — BFS Erreichbarkeit — 2018 edition (back-series for change) | **OK** | 1 | 65.7 MB | ID_28 | clean | BFS GEOSTAT open download. |
| `bfs_gemeindegrenzen` — Generalisierte Gemeindegrenzen — commune / district / canton geometry | **OK** | 1 | 10.1 MB | ID_18, ID_30 | clean | BFS open download. |
| `bfs_referendum_commune` — Volksabstimmungen — results at commune level since 1960 (PX cube px-x-1703030000_101) | **OK** | 1 | 50.2 MB | ID_30 | clean | BFS open data (PX-Web), free reuse with attribution. |
| `bfs_uspat_units` — USPAT / USPAT2 — basic spatial statistical units (sub-communal, merger-stable) | **OK** | 1 | 27.7 MB | — | clean | BFS open download. |
| `bs_schallpegel_measured` — Smart Climate Schallpegelmessungen BS (100087) — MEASURED hourly Leq | **OK** | 1 | 194.0 MB | ID_09, ID_14 | clean | Open data Kanton Basel-Stadt (data.bs.ch), free reuse with attribution. |
| `ge_arbres_isoles` — Inventaire cantonal des arbres isolés GE — every non-forest tree, 29 attributes, 1976→ weekly | **OK** | 1 | 11.5 MB | ID_04, ID_07, ID_02, ID_21, ID_10 | clean | SITG accès libre (federal diffusion level A). |
| `ge_cad_bati_projet` — Bâtiments projetés GE (CAD_BATI_PROJET) — planned / permitted but unbuilt | **OK** | 1 | 1.9 MB | ID_29, ID_21 | clean | SITG accès libre. |
| `ge_cad_batiment_histo` — Historique des bâtiments GE (CAD_BATIMENT_HISTO) — every building change since Dec 2003 | **OK** | 1 | 9.8 MB | ID_21, ID_29 | clean | SITG accès libre. |
| `ge_cad_batiment_horsol` — Bâtiments hors-sol GE (CAD_BATIMENT_HORSOL) — building polygons with construction period | **OK** | 1 | 17.1 MB | ID_21, ID_20, ID_06 | clean | SITG accès libre. |
| `ge_gmo_carrefour` — Graphe de la mobilité GE — junctions (GMO_CARREFOUR) | **OK** | 1 | 564.9 KB | ID_27, ID_28 | clean | SITG accès libre. |
| `ge_mobilier_urbain` — Mobilier urbain GE — benches, shelters, bins, barriers | **OK** | 1 | 7.4 MB | ID_15, ID_26, ID_14 | clean | SITG accès libre. |
| `geodienste_service_matrix` — geodienste.ch — harmonised cantonal service/access matrix (AV, Nutzungsplanung, LWB, …) | **OK** | 1 | 3.3 MB | ID_31, ID_27, ID_06, ID_29 | clean | Open metadata (KGK-CGC). The underlying AV/NPL bulk files are per-canton: 20 cantons free, 6 require Freigabe (JU, LU, NE, NW, OW, VD). |
| `gwr_regbl_bulk` — GWR / RegBL — Federal Register of Buildings & Dwellings, national bulk export | **OK** | 1 | 901.2 MB | ID_01, ID_06, ID_18, ID_19, ID_21, ID_25, ID_29 | clean | Open data, no registration (BFS / public.madd.bfs.admin.ch). Free reuse, attribution BFS. |
| `ivs_nat` — IVS — Inventar historischer Verkehrswege, national significance | **OK** | 2 | 60.5 MB | ID_20, ID_21, ID_27 | clean | Open download via BGDI (ASTRA / ViaStoria). |
| `ivs_reg_loc` — IVS — regional and local significance (much denser than the national set) | **OK** | 2 | 71.0 MB | ID_20, ID_21, ID_27 | clean | Open download via BGDI (ASTRA / cantons). |
| `kgs_inventar` — KGS — Kulturgüterschutzinventar, A-objects (national significance) | **OK** | 1 | 474.4 KB | ID_20, ID_18, ID_05 | clean | Open via geo.admin / opendata.swiss (BABS). B-objects are held by cantons — Group C. |
| `oereb_access_points` — ÖREB-Kataster — per-commune availability and the responsible data-office access point (name, address, service URL) | **OK** | 1 | 1.6 MB | ID_31, ID_29, ID_25 | amber | geo.admin.ch open data (swisstopo / cadastre.ch layer ch.swisstopo-vd.stand-oerebkataster). |
| `osm_switzerland` — OpenStreetMap Switzerland full extract (Geofabrik) | **OK** | 1 | 516.3 MB | ID_02, ID_04, ID_11, ID_12, ID_13, ID_14, ID_15, ID_19, ID_24, ID_25, ID_26, ID_27, ID_28 | clean | ODbL 1.0 (share-alike). Derived databases must be released under ODbL. |
| `statent_hectare` — STATENT — structural business statistics, hectare geodata (NOGA employment / establishments) | **OK** | 1 | 13.0 MB | ID_24, ID_25, ID_28 | clean | BFS GEOSTAT open download. Values 1–4 clustered to '4'; unclustered on justified request under a data-protection agreement. |
| `statpop_hectare` — STATPOP — population & households, hectare geodata (incl. residence duration / prior residence) | **OK** | 1 | 12.5 MB | ID_22, ID_23, ID_24 | clean | BFS GEOSTAT open download. Absolute values 1–3 are clustered to '3'; unclustered hectare data only under a data-protection agreement. |
| `swissnames3d` — swissNAMES3D — ~490,000 named objects (points / lines / polygons) with type and name language | **OK** | 2 | 247.5 MB | ID_13, ID_16, ID_18, ID_21, ID_03 | clean | swisstopo OGD — free use with source attribution. (STAC `license` field reads 'proprietary'; the product page states free OGD.) |
| `swissvotes` — Swissvotes — every federal ballot 1848→ with commune-level results and per-proposal metadata | **OK** | 3 | 5.3 MB | ID_30, ID_18, ID_31 | clean | Open download (Année Politique Suisse, Universität Bern). Citation required. |
| `wikidata_ch_geo_entities` — Wikidata Swiss geo-entities — every item with country=Switzerland and a coordinate | **OK** | 3 | 32.9 MB | ID_05, ID_11, ID_16, ID_18, ID_20 | clean | CC0 (Wikidata). |
| `zh_abstimmungen_seit1933` — Abstimmungsresultate Stadt Zürich seit 1933 (Wahlkreis-level, sub-communal) | **OK** | 1 | 2.3 MB | ID_30 | clean | Open data Stadt Zürich, CC0. |
| `zh_bauminventar` — Bauminventar Zürich — tree points + 3D crown model | **OK** | 2 | 1.0 GB | ID_04, ID_07, ID_02 | clean | Open Data Stadt Zürich, CC0. |
| `zh_baumkataster` — Baumkataster Stadt Zürich — individual tree points (<1 cm–30 cm accuracy) | **OK** | 2 | 645.2 MB | ID_04, ID_09, ID_26, ID_07 | clean | Open Data Stadt Zürich, CC0. |
| `zh_bevoelkerungsbefragung` — Bevölkerungsbefragung Stadt Zürich — 200+ attributes, Stadtquartier level, 1999–2025 | **OK** | 3 | 118.3 MB | ID_10, ID_14, ID_22, ID_24, ID_25, ID_28, ID_30 | clean | Open Data Stadt Zürich, CC0 — fully open, no request procedure. |
| `zh_gruenflaechen` — Grünflächen Zürich — green-space polygons | **OK** | 1 | 94.3 MB | ID_04, ID_28, ID_26 | clean | Open Data Stadt Zürich, CC0. |
| `zh_oeffentliche_beleuchtung` — Öffentliche Beleuchtung Zürich — every luminaire with type and orientation angle | **OK** | 1 | 10.3 MB | ID_14, ID_09, ID_08 | clean | Open Data Stadt Zürich, CC0. Weekly update. |
| `zh_sitzbankkataster` — Sitzbankkataster Zürich — every public bench with model type | **OK** | 1 | 1.7 MB | ID_15, ID_26, ID_14, ID_24 | clean | Open Data Stadt Zürich, CC0. |
| `zh_spielplaetze` — POI öffentliche Spielplätze Zürich | **OK** | 2 | 441.6 KB | ID_26, ID_28, ID_24 | clean | Open Data Stadt Zürich, CC0. |

**Total tier-1 bytes on `/media/jubooz/DISK_2/proxy_data`: 4.5 GB (4,875,689,171 bytes).**

### 2.2 Acquired files (bytes · sha256 · retrieved)

**`bfs_bildungsstand_hectare`** — Bildungsstand (educational attainment) — hectare / USPAT / commune  
licence: BFS GEOSTAT open download (swisstopo BGDI distribution).  
note: The open ladder for ID_23 while the Swiss-SEP request (Group C) is pending.  

| file | bytes | sha256 | HTTP | retrieved |
|---|---|---|---|---|
| `bildungsstand_2023_gmde_2056.csv` | 92,396 | `99cd8e275e489505…` | 200 | 2026-08-04T14:40:18+00:00 |
| `bildungsstand_2023_ha_2056.csv` | 6,256,064 | `589271db993fb72d…` | 200 | 2026-08-04T14:40:21+00:00 |
| `bildungsstand_2023_uspat_2056.csv` | 230,359 | `401124bcce9bd364…` | 200 | 2026-08-04T14:40:22+00:00 |

**`bfs_erreichbarkeit`** — BFS "Dienstleistungen für die Bevölkerung – Erreichbarkeit" (35 service categories per inhabited hectare)  
licence: BFS GEOSTAT open download (opendata.swiss OPEN).  
note: Ready-made national ID_28; inputs are STATENT + ARE + swissTLM3D only.  

| file | bytes | sha256 | HTTP | retrieved |
|---|---|---|---|---|
| `erreichbarkeit_2056.csv` | 253,847,073 | `83f55f2a6a9b71af…` | 200 | 2026-08-04T14:40:04+00:00 |
| `erreichbarkeit_2056.gpkg` | 232,992,768 | `6e357d320320b021…` | 200 | 2026-08-04T14:40:08+00:00 |
| `erreichbarkeit.zip` | 528,993 | `817b24915a062f95…` | 200 | 2026-08-04T14:40:10+00:00 |

**`bfs_erreichbarkeit_2018`** — BFS Erreichbarkeit — 2018 edition (back-series for change)  
licence: BFS GEOSTAT open download.  

| file | bytes | sha256 | HTTP | retrieved |
|---|---|---|---|---|
| `bfs_erreichbarkeit_2018.zip` | 68,940,133 | `b1b777e65f7ea2dd…` | 200 | 2026-08-04T14:40:16+00:00 |

**`bfs_gemeindegrenzen`** — Generalisierte Gemeindegrenzen — commune / district / canton geometry  
licence: BFS open download.  
note: Join geometry for every commune-level proxy (turnout, Swissvotes, language shares).  

| file | bytes | sha256 | HTTP | retrieved |
|---|---|---|---|---|
| `Generalisierte_Gemeindegrenzen__Geodaten.zip` | 10,584,579 | `9a8bd6d35679d287…` | 200 | 2026-08-04T14:40:26+00:00 |

**`bfs_referendum_commune`** — Volksabstimmungen — results at commune level since 1960 (PX cube px-x-1703030000_101)  
licence: BFS open data (PX-Web), free reuse with attribution.  
note: Eligible voters, turnout and yes-share per proposal per commune — the cleanest ID_30 spine.  

| file | bytes | sha256 | HTTP | retrieved |
|---|---|---|---|---|
| `volksabstimmungen_gemeinde_seit1960.px` | 52,597,777 | `e5b170013c162ac8…` | 200 | 2026-08-04T14:40:49+00:00 |

**`bfs_uspat_units`** — USPAT / USPAT2 — basic spatial statistical units (sub-communal, merger-stable)  
licence: BFS open download.  
note: Unit-of-analysis geometry, not a proxy: finer than commune and stable across commune mergers.  

| file | bytes | sha256 | HTTP | retrieved |
|---|---|---|---|---|
| `Raumbezogene_statistische_Grundeinheiten__USPAT____Geodaten__GeoPackage.zip` | 29,063,889 | `65a5b603afb39b50…` | 200 | 2026-08-04T14:40:25+00:00 |

**`bs_schallpegel_measured`** — Smart Climate Schallpegelmessungen BS (100087) — MEASURED hourly Leq  
licence: Open data Kanton Basel-Stadt (data.bs.ch), free reuse with attribution.  
note: The ONLY physical sound measurement in the survey — fully independent of the sonBASE/sonROAD modelled lineage. Use it to falsify every modelled-noise result.  

| file | bytes | sha256 | HTTP | retrieved |
|---|---|---|---|---|
| `bs_schallpegel_measured_100087.csv` | 203,454,368 | `40033b42eff9bb3c…` | 200 | 2026-08-04T14:49:55+00:00 |

**`ge_arbres_isoles`** — Inventaire cantonal des arbres isolés GE — every non-forest tree, 29 attributes, 1976→ weekly  
licence: SITG accès libre (federal diffusion level A).  
note: The only source that can calibrate what the national VHM/Habitat raster is actually seeing (planted vs self-seeded).  

| file | bytes | sha256 | HTTP | retrieved |
|---|---|---|---|---|
| `SIPV_ICA_ARBRE_ISOLE-SHP.zip` | 12,075,886 | `47fea253347cce21…` | 200 | 2026-08-04T14:42:19+00:00 |

**`ge_cad_bati_projet`** — Bâtiments projetés GE (CAD_BATI_PROJET) — planned / permitted but unbuilt  
licence: SITG accès libre.  

| file | bytes | sha256 | HTTP | retrieved |
|---|---|---|---|---|
| `CAD_BATI_PROJET-SHP.zip` | 1,996,838 | `e354bba9c2ed6073…` | 200 | 2026-08-04T14:42:24+00:00 |

**`ge_cad_batiment_histo`** — Historique des bâtiments GE (CAD_BATIMENT_HISTO) — every building change since Dec 2003  
licence: SITG accès libre.  
note: The completeness check on GWR's demolition field, which is its known weakness.  

| file | bytes | sha256 | HTTP | retrieved |
|---|---|---|---|---|
| `CAD_BATIMENT_HISTO-SHP.zip` | 10,264,681 | `2cf358af731ae19d…` | 200 | 2026-08-04T14:42:23+00:00 |

**`ge_cad_batiment_horsol`** — Bâtiments hors-sol GE (CAD_BATIMENT_HORSOL) — building polygons with construction period  
licence: SITG accès libre.  

| file | bytes | sha256 | HTTP | retrieved |
|---|---|---|---|---|
| `CAD_BATIMENT_HORSOL-SHP.zip` | 17,977,373 | `e0fee25b45c618a8…` | 200 | 2026-08-04T14:42:27+00:00 |

**`ge_gmo_carrefour`** — Graphe de la mobilité GE — junctions (GMO_CARREFOUR)  
licence: SITG accès libre.  
note: Explicit node degree for a formal permeability metric (ID_27).  

| file | bytes | sha256 | HTTP | retrieved |
|---|---|---|---|---|
| `GMO_CARREFOUR-SHP.zip` | 578,421 | `f43abf9bf3419928…` | 200 | 2026-08-04T14:42:28+00:00 |

**`ge_mobilier_urbain`** — Mobilier urbain GE — benches, shelters, bins, barriers  
licence: SITG accès libre.  
note: Inventory URL points at the OTC marquage/mobilier layer; the open bulk file is OTC_MARQUAGE_REG_MOBILIER.  

| file | bytes | sha256 | HTTP | retrieved |
|---|---|---|---|---|
| `OTC_MARQUAGE_REG_MOBILIER-SHP.zip` | 7,713,750 | `7d4efc80b782129b…` | 200 | 2026-08-04T14:42:20+00:00 |

**`geodienste_service_matrix`** — geodienste.ch — harmonised cantonal service/access matrix (AV, Nutzungsplanung, LWB, …)  
licence: Open metadata (KGK-CGC). The underlying AV/NPL bulk files are per-canton: 20 cantons free, 6 require Freigabe (JU, LU, NE, NW, OW, VD).  
note: AV parcel bulk is NOT a single URL — geodienste issues per-canton download packages. This entry acquires the machine-readable access matrix so the per-canton fetch can be driven from data instead of guesswork; the AV bulk itself is recorded as av_parcels_bulk (tier 3).  

| file | bytes | sha256 | HTTP | retrieved |
|---|---|---|---|---|
| `geodienste_services.json` | 3,488,099 | `91e28466a1a5e504…` | 200 | 2026-08-04T14:41:25+00:00 |

**`gwr_regbl_bulk`** — GWR / RegBL — Federal Register of Buildings & Dwellings, national bulk export  
licence: Open data, no registration (BFS / public.madd.bfs.admin.ch). Free reuse, attribution BFS.  
note: Refreshed daily; `gstat` status codes take ID_29 from commune to ~10 m.  

| file | bytes | sha256 | HTTP | retrieved |
|---|---|---|---|---|
| `gwr_regbl_ch.zip` | 944,992,499 | `0eaf9b2f000e5d51…` | 200 | 2026-08-04T14:39:52+00:00 |

**`ivs_nat`** — IVS — Inventar historischer Verkehrswege, national significance  
licence: Open download via BGDI (ASTRA / ViaStoria).  

| file | bytes | sha256 | HTTP | retrieved |
|---|---|---|---|---|
| `ivs-nat_2056.mdb.zip` | 49,914,004 | `95c98bd7e99e19bd…` | 200 | 2026-08-04T14:40:38+00:00 |
| `ivs-nat_2056.xtf.zip` | 13,521,868 | `2371028c4018ffba…` | 200 | 2026-08-04T14:40:40+00:00 |

**`ivs_reg_loc`** — IVS — regional and local significance (much denser than the national set)  
licence: Open download via BGDI (ASTRA / cantons).  

| file | bytes | sha256 | HTTP | retrieved |
|---|---|---|---|---|
| `ivs-reg_loc_2056.mdb.zip` | 49,914,004 | `95c98bd7e99e19bd…` | 200 | 2026-08-04T14:40:43+00:00 |
| `ivs-reg_loc_2056.xtf.zip` | 24,574,606 | `e8ce3ec288842037…` | 200 | 2026-08-04T14:40:45+00:00 |

**`kgs_inventar`** — KGS — Kulturgüterschutzinventar, A-objects (national significance)  
licence: Open via geo.admin / opendata.swiss (BABS). B-objects are held by cantons — Group C.  
note: BABS civil-protection lineage, NOT BAFU landscape policy -> clean, unlike ISOS.  

| file | bytes | sha256 | HTTP | retrieved |
|---|---|---|---|---|
| `kulturgueter_2056.xtf.zip` | 485,772 | `a8a1a5e485b67445…` | 200 | 2026-08-04T14:40:35+00:00 |

**`oereb_access_points`** — ÖREB-Kataster — per-commune availability and the responsible data-office access point (name, address, service URL)  
licence: geo.admin.ch open data (swisstopo / cadastre.ch layer ch.swisstopo-vd.stand-oerebkataster).  
note: AMBER wherever the restriction read out is zoning-based (LABES neu_20 upstream). This is the ACCESS-POINT directory, not the parcel extracts: bulk ÖREB vector varies by canton and the per-parcel extract is an M2M call per parcel.  

| file | bytes | sha256 | HTTP | retrieved |
|---|---|---|---|---|
| `oereb_access_points.json` | 1,714,888 | `4bf8fc2c6bc614c9…` | 200 | 2026-08-04T14:41:08+00:00 |

**`osm_switzerland`** — OpenStreetMap Switzerland full extract (Geofabrik)  
licence: ODbL 1.0 (share-alike). Derived databases must be released under ODbL.  
note: Construct overlap with LABES ind35 for the footpath layers — usable, declare the overlap. Contributor-biased: rural sparsity is 'not mapped', not 'not there' (ID_14/ID_15 completeness function must be estimated against the Zürich cadastres).  

| file | bytes | sha256 | HTTP | retrieved |
|---|---|---|---|---|
| `switzerland-latest.osm.pbf` | 541,431,236 | `ff88ddf6bec60891…` | 200 | 2026-08-04T14:41:49+00:00 |

**`statent_hectare`** — STATENT — structural business statistics, hectare geodata (NOGA employment / establishments)  
licence: BFS GEOSTAT open download. Values 1–4 clustered to '4'; unclustered on justified request under a data-protection agreement.  
note: 794 NOGA activities -> Simpson index per hectare for ID_25.  

| file | bytes | sha256 | HTTP | retrieved |
|---|---|---|---|---|
| `statent_geodaten_latest.zip` | 13,614,222 | `768dce5cba6200e4…` | 200 | 2026-08-04T14:39:59+00:00 |

**`statpop_hectare`** — STATPOP — population & households, hectare geodata (incl. residence duration / prior residence)  
licence: BFS GEOSTAT open download. Absolute values 1–3 are clustered to '3'; unclustered hectare data only under a data-protection agreement.  
note: Closes ID_22 (Anwesenheitsdauer in der Gemeinde, Wohnort vor einem Jahr). The geo.admin STAC CSV carries inhabitant counts ONLY — the full variable set is this DAM bulk.  

| file | bytes | sha256 | HTTP | retrieved |
|---|---|---|---|---|
| `statpop_geodaten_latest.zip` | 13,156,696 | `af09dda6c013a30b…` | 200 | 2026-08-04T14:39:55+00:00 |

**`swissnames3d`** — swissNAMES3D — ~490,000 named objects (points / lines / polygons) with type and name language  
licence: swisstopo OGD — free use with source attribution. (STAC `license` field reads 'proprietary'; the product page states free OGD.)  
note: Off-the-shelf Lynchian landmark field; the computed type-profile rarity route for ID_05/ID_16.  

| file | bytes | sha256 | HTTP | retrieved |
|---|---|---|---|---|
| `swissnames3d_2026_2056.csv.zip` | 32,619,390 | `e488e19f10a392e7…` | 200 | 2026-08-04T14:40:29+00:00 |
| `swissnames3d_2026_2056.shp.zip` | 226,894,072 | `ff00d98f35c9eaee…` | 200 | 2026-08-04T14:40:33+00:00 |

**`swissvotes`** — Swissvotes — every federal ballot 1848→ with commune-level results and per-proposal metadata  
licence: Open download (Année Politique Suisse, Universität Bern). Citation required.  

| file | bytes | sha256 | HTTP | retrieved |
|---|---|---|---|---|
| `swissvotes_dataset.csv` | 2,720,656 | `5c32d0d6e61e9ce9…` | 200 | 2026-08-04T14:40:51+00:00 |
| `swissvotes_dataset.xlsx` | 2,392,900 | `937d1876b6e10650…` | 200 | 2026-08-04T14:40:53+00:00 |
| `swissvotes_codebook_de.pdf` | 418,704 | `8f2911a0f18e5d4f…` | 200 | 2026-08-04T14:40:55+00:00 |

**`wikidata_ch_geo_entities`** — Wikidata Swiss geo-entities — every item with country=Switzerland and a coordinate  
licence: CC0 (Wikidata).  
note: Also the join key to Wikipedia pageviews (ID_11) via the sitelink — see wikipedia_pageviews (tier 3, API harvest).  

| file | bytes | sha256 | HTTP | retrieved |
|---|---|---|---|---|
| `wikidata_ch_geo_entities__entities.json` | 15,812,684 | `47e5709a074a7fd5…` | 200 | 2026-08-04T14:55:41+00:00 |
| `wikidata_ch_geo_entities__types.json` | 15,876,465 | `e4d47752f98a8a90…` | 200 | 2026-08-04T14:58:22+00:00 |
| `wikidata_ch_geo_entities__dewiki_sitelinks.json` | 2,826,785 | `35200d2ff7b0459e…` | 200 | 2026-08-04T14:59:17+00:00 |

**`zh_abstimmungen_seit1933`** — Abstimmungsresultate Stadt Zürich seit 1933 (Wahlkreis-level, sub-communal)  
licence: Open data Stadt Zürich, CC0.  
note: Fine test for whether within-commune turnout variation is large enough to matter.  

| file | bytes | sha256 | HTTP | retrieved |
|---|---|---|---|---|
| `abstimmungen_seit1933.csv` | 2,384,445 | `2cd8d4814d1a536e…` | 200 | 2026-08-04T14:40:57+00:00 |

**`zh_bauminventar`** — Bauminventar Zürich — tree points + 3D crown model  
licence: Open Data Stadt Zürich, CC0.  

| file | bytes | sha256 | HTTP | retrieved |
|---|---|---|---|---|
| `bauminventar.geojson` | 65,564,743 | `8e68a7e8453b533a…` | 200 | 2026-08-04T15:03:38+00:00 |
| `bauminventar_3d.geojson` | 1,029,696,110 | `844d4611775f51b2…` | 200 | 2026-08-04T15:04:35+00:00 |

**`zh_baumkataster`** — Baumkataster Stadt Zürich — individual tree points (<1 cm–30 cm accuracy)  
licence: Open Data Stadt Zürich, CC0.  

| file | bytes | sha256 | HTTP | retrieved |
|---|---|---|---|---|
| `baumkataster_baumstandorte.geojson` | 46,189,711 | `11b48fa51330cd5c…` | 200 | 2026-08-04T15:03:17+00:00 |
| `baumkataster_kronendurchmesser.geojson` | 630,332,274 | `fdaadc9818a37d54…` | 200 | 2026-08-04T15:03:35+00:00 |

**`zh_bevoelkerungsbefragung`** — Bevölkerungsbefragung Stadt Zürich — 200+ attributes, Stadtquartier level, 1999–2025  
licence: Open Data Stadt Zürich, CC0 — fully open, no request procedure.  
note: LOAD-BEARING. Every national landscape-perception survey is RED (LABES/OPS, Kienast 2020, WSL characteristic landscapes), so this is the only open, repeated Swiss human-rating series available for ID_10 / ID_14. City-only — report as an urban finding.  

| file | bytes | sha256 | HTTP | retrieved |
|---|---|---|---|---|
| `fragebogen_bvb_2025.pdf` | 85,728 | `b497ef711eb9ffea…` | 200 | 2026-08-04T14:42:09+00:00 |
| `Codeliste_BVB_OGD.csv` | 437,720 | `9a1c67c965d5194b…` | 200 | 2026-08-04T14:42:11+00:00 |
| `BEV473OD4732.csv` | 123,496,028 | `7a3e4b73fc57cb86…` | 200 | 2026-08-04T14:42:17+00:00 |

**`zh_gruenflaechen`** — Grünflächen Zürich — green-space polygons  
licence: Open Data Stadt Zürich, CC0.  

| file | bytes | sha256 | HTTP | retrieved |
|---|---|---|---|---|
| `gruenflaechen.geojson` | 98,879,851 | `69f8c82e15b7ac23…` | 200 | 2026-08-04T15:03:14+00:00 |

**`zh_oeffentliche_beleuchtung`** — Öffentliche Beleuchtung Zürich — every luminaire with type and orientation angle  
licence: Open Data Stadt Zürich, CC0. Weekly update.  
note: Conceptual overlap only with the LABES VIIRS night-light indicator — fixture geometry vs satellite radiance is a different measurement.  

| file | bytes | sha256 | HTTP | retrieved |
|---|---|---|---|---|
| `ewz_brennstelle_p.geojson` | 10,807,807 | `8c11ea8c0947babc…` | 200 | 2026-08-04T15:03:08+00:00 |

**`zh_sitzbankkataster`** — Sitzbankkataster Zürich — every public bench with model type  
licence: Open Data Stadt Zürich, CC0.  
note: The only physical measurement of the Gehl-derived appropriation construct in the country (with GE and Lausanne).  

| file | bytes | sha256 | HTTP | retrieved |
|---|---|---|---|---|
| `bankstandorte_ogd.geojson` | 1,797,631 | `b4a0047986f18a8b…` | 200 | 2026-08-04T15:03:06+00:00 |

**`zh_spielplaetze`** — POI öffentliche Spielplätze Zürich  
licence: Open Data Stadt Zürich, CC0.  

| file | bytes | sha256 | HTTP | retrieved |
|---|---|---|---|---|
| `poi_spielplatz_view.geojson` | 373,695 | `af3156ce5292502c…` | 200 | 2026-08-04T15:04:36+00:00 |
| `poi_spielplatz_att.geojson` | 78,530 | `fcc270e0e0388ccc…` | 200 | 2026-08-04T15:04:38+00:00 |

## 3. Tier 2 — very large national rasters: measured, NOT downloaded

Disk is the binding constraint, not effort. These are recorded with a measured or extrapolated size so the download decision is an informed one.

| dataset | size class | measured / estimated | basis | indicators | decision aid |
|---|---|---|---|---|---|
| `habitat_map_v1_1` — Habitat Map of Switzerland v1.1 (WSL, TypoCH) — 1 m wall-to-wall habitat raster | large | **12.9 GB worst case** | declared: ZIP 12.9 GB; ZIP 12.9 GB; tif 4.0 GB; ZIP 3.0 GB — **smallest usable distribution 3.0 GB** (licence field: WSL Data Policy) | ID_02, ID_04, ID_05 | Remote-sensing-derived, so causally clean exactly where LABES greenness/naturalness would not be. Take the GeoTIFF, not the 13.9 GB file geodatabase. |
| `sonbase_noise` — sonBASE — road and rail noise, 10 m raster, national (day + night) | medium | **2.1 GB** | 1 sampled tiles, mean 527.7 MB × 4 units (road day + road night + rail day + rail night) | ID_09, ID_14, ID_08 | AMBER only if a LABES quiet-area/noise indicator is invoked. Measured here rather than downloaded because it is a judgement call, not because it is big: at ~0.5 GB per layer it is comfortably affordable and is a strong candidate for promotion to tier 1 alongside the Basel measured-Leq falsifier. |
| `swissalti3d_05m` — swissALTI3D — 0.5 m bare-earth DTM, national | huge | **409.2 GB** | 12 sampled tiles, mean 9.6 MB × 43,649 units (geodata/ch.swisstopo.swissalti3d-IpCuIEGd.csv line count) | ID_03, ID_07, ID_06 | The repo already holds the tile-URL list geodata/ch.swisstopo.swissalti3d-IpCuIEGd.csv (43,649 tiles, 2 m level) and dem_cache/ is EMPTY. Recommended: take the 2 m level nationally, or clip 0.5 m to a buffer around the corpus frames. |
| `swissalti3d_2m` — swissALTI3D — 2 m DTM, national (the affordable level of the same product) | large | **26.3 GB** | 12 sampled tiles, mean 630.8 KB × 43,649 units (geodata/ch.swisstopo.swissalti3d-IpCuIEGd.csv line count) | ID_03, ID_07, ID_06 | Same product, 16x fewer bytes per tile. 2 m is already far below any plausible perceptual scale and below the h3 r6/r7 join unit — this, not 0.5 m, is the defensible national take. The held tile list is ALREADY the 2 m URL set, so this needs no new resolution. |
| `swissimage_10cm` — swissIMAGE 10 cm orthophoto mosaic, national | huge | **1.8 TB** | 8 sampled tiles, mean 42.5 MB × 43,649 units (1 km2 tiling of CH) | ID_02, ID_04, ID_07 | Multi-TB. Plan-view complement only; not required by any indicator route in the derivation plan. Clip if ever needed. |
| `swisssurface3d_lidar` — swissSURFACE3D — classified LiDAR point cloud, national | huge | **2.3 TB** | 12 sampled tiles, mean 56.4 MB × 43,649 units (1 km2 tiling of CH, taken equal to the swissALTI3D tile count) | ID_07, ID_06, ID_02, ID_03 | Tens of TB nationally. Do NOT mirror. Sky-view-factor / viewshed work must run on a corpus-buffer clip, or on the swisssurface3d-raster derivative. |
| `vhm_lfi_1m` — Vegetationshöhenmodell NFI (VHM) — 1 m vegetation height, national | large | **6.4 GB** | 4 sampled tiles, mean 6.4 GB × 1 units (one national raster per epoch) | ID_07, ID_06, ID_04, ID_12 | ~1/6 of CH refreshed annually, leaf-on; a historical VHM also exists. Distributed as one national file per epoch, so the size class is per-epoch, not per-tile. |

## 4. Still needs a formal request, or is unobtainable

### `av_parcels_bulk` — Amtliche Vermessung (AV) — cadastral parcels, building footprints, address points

- **Access group:** A_per_canton (see inventory §5)
- **Indicators at stake:** ID_31, ID_27, ID_06, ID_29
- **Why it is not here:** geodienste.ch does not expose a single stable bulk URL per theme: downloads are assembled per canton behind a request/token form, and 6 cantons additionally require an approval. Drive the per-canton fetch from geodienste_services.json (acquired in tier 1), then run one request per free canton.
- **Next action:** Parse geodienste_services.json for theme=av, select the 20 free cantons, and script the per-canton package request. Submit Freigabe forms for JU/LU/NE/NW/OW/VD (inventory §5 Group C item 4).

### `bfs_unclustered_hectare` — BFS unclustered hectare data (STATPOP + STATENT without the 1–3→3 / 1–4→4 suppression)

- **Access group:** C (see inventory §5)
- **Indicators at stake:** ID_22, ID_23, ID_24, ID_25
- **Why it is not here:** The clustered public files suppress exactly the sparse rural hectares where the corpus is most distinctive.
- **Next action:** Draft the BFS data-protection agreement (inventory §5 Group C item 2).

### `gemeindemonitoring` — Gemeindeschreiberbefragung / Nationales Gemeindemonitoring — census of all ~2,100 communes, 7 waves 1988–2023

- **Access group:** B (B = registration/API key)
- **Indicators at stake:** ID_30, ID_31, ID_29
- **Why it is not here:** Not on Harvard Dataverse under either 'Gemeindeschreiberbefragung' or 'Gemeindemonitoring' (both searched 2026-08-04, 0 hits). The open route is SWISSUbase registration, i.e. Group B, not Group A.
- **Next action:** Register a SWITCH edu-ID and sign the SWISSUbase usage contract — it also unlocks SHP, MOSAiCH, Selects, VOTO and the Environmental Panel. Highest-value Group-B item (inventory §5).

### `grundbuch_ownership` — Grundbuch / registre foncier — parcel ownership records

- **Access group:** E (see inventory §5)
- **Indicators at stake:** ID_31
- **Why it is not here:** No bulk owner extract exists at any price. This is a hard constraint on ID_31, not a TODO.
- **Next action:** None. Use AV parcel fragmentation (av_parcels_bulk) as the causally independent substitute and report the ownership half as unmeasurable in Switzerland.

### `kgs_b_objects` — KGS B-objects (~10,000 regional-significance cultural properties)

- **Access group:** C (see inventory §5)
- **Indicators at stake:** ID_20, ID_18, ID_05
- **Why it is not here:** Only A-objects (3,400) are federally published; those are acquired as kgs_inventar.
- **Next action:** Per-canton request (inventory §5 Group C item 5).

### `swiss_sep` — Swiss-SEP — socio-economic index on the 50 nearest households around every geocoded building

- **Access group:** C (see inventory §5)
- **Indicators at stake:** ID_23, ID_29
- **Why it is not here:** Formal request with the longest latency in the whole plan.
- **Next action:** Start the SNC/Swiss-SEP application NOW (inventory §5 Group C item 1); run on bfs_bildungsstand_hectare meanwhile and treat Swiss-SEP as the confirmatory pass.

### `wikipedia_pageviews` — Wikipedia pageviews per geolocated article (daily since 2015)

- **Access group:** A_api_harvest (see inventory §5)
- **Indicators at stake:** ID_11, ID_16, ID_18
- **Why it is not here:** Not a file: one REST call per article per period. Requires the article list first, which comes from wikidata_ch_geo_entities (tier 1, acquired).
- **Next action:** After wikidata_ch_geo_entities lands, extract the de/fr/it sitelinks and harvest https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/... at ~50 req/s ceiling. Declare the construct distance: this is RECORDED, directed attention, not Kaplan fascination (inventory §6).

### `zh_baumhoehen_chm_2022` — Baumhöhen 2022 Zürich — 50 cm LiDAR canopy height model

- **Access group:** A_portal_defect (see inventory §5)
- **Indicators at stake:** ID_04, ID_07, ID_02, ID_06, ID_21
- **Why it is not here:** PORTAL DEFECT, verified 2026-08-04: the GeoTIFF download URL published in the CKAN metadata (www.stadt-zuerich.ch/geodaten/download/Baumhoehen_2022__CHM_aus_Lidar_?format=10010) returns the geoportal's JavaScript application shell — a 27 KB HTML page served with HTTP 200 — not the raster. The same defect affects every www.stadt-zuerich.ch/geodaten/download/ URL. For the VECTOR layers the WFS endpoint is the working substitute (used here); for this RASTER there is no WFS and no WCS (checked: /wcs/geoportal/... returns 404), only WMS/WMTS.
- **Next action:** Request the GeoTIFF directly from GIS Stadt Zürich, or accept the WMS/WMTS tiles. Do NOT re-derive a height model from map tiles.

## 5. Corrections to `v2/swiss_spatial_data_inventory.md`

Each item below was established **by fetching**, not by reading a page. `severity` `silent-corruption` means the wrong bytes arrive under HTTP 200 — that class must be fixed in the inventory, because a future run will otherwise repeat it and not notice.

| # | severity | inventory rows | what is wrong |
|---|---|---|---|
| `zh_geodaten_download_app_shell` | **silent-corruption** | 49, 50, 54, 55, 57, 58, 116 | Every `https://www.stadt-zuerich.ch/geodaten/download/<Layer>?format=NNNNN` URL — the download URL that data.stadt-zuerich.ch itself publishes in its CKAN resource metadata — returns the geoportal's JavaScript APPLICATION SHELL: a… |
| `kgs_url_points_at_fribourg` | **wrong-url** | 16 | `https://opendata.swiss/de/dataset/kgs-inventar` is a CANTON OF FRIBOURG PBC record ("Inventaire PBC (Fribourg)") whose four resources are all HTML links to the Fribourg geoportal. It is not the national KGS A-object inventory and… |
| `statpop_stac_is_counts_only` | **wrong-url** | 163, 164 | Row 164 - the entry that closes ID_22 - points at opendata.swiss `bevolkerungsstatistik-einwohner`, whose only machine-readable geodata is the geo.admin collection `ch.bfs.volkszaehlung-bevoelkerungsstatistik_einwohner`. That CSV … |
| `bfs_geostat_needs_dam_api` | **access-route** | 163, 165, 167, 168, 169, 170 | No BFS GEOSTAT hectare product is exposed as a direct download resource on opendata.swiss: the CKAN resources are `.html` landing pages, and the download list on the bfs.admin.ch page is rendered client-side by a `wgl-bfs-asset-li… |
| `ivs_nat_and_regloc_share_one_mdb` | **duplicate** | 17, 18 | The `.mdb.zip` asset of `ch.astra.ivs-nat` and of `ch.astra.ivs-reg_loc` are the SAME FILE - identical 49,914,004 bytes, identical sha256 95c98bd7e99e19bd…085f. Only the INTERLIS `.xtf` differs (13.5 MB national vs 24.6 MB regiona… |
| `oereb_cadastre_host_dead` | **dead-url** | 4 | `https://oereb.cadastre.ch/` does not resolve (DNS NXDOMAIN), and `www.cadastre.ch/.../oereb.html` returns 404. There is no single national ÖREB bulk endpoint.… |
| `geodienste_no_bulk_url` | **access-route** | 1, 6, 9, 11, 109 | `https://www.geodienste.ch/downloads/av` is a human page carrying three links (two locale switches and an ATOM feed); there is no stable per-theme, per-canton bulk URL. The §5 claim that geodienste "converts 26 acquisitions into o… |
| `gemeindemonitoring_not_on_dataverse` | **wrong-access-group** | 194 | Row 194 states the waves are available via "SWISSUbase (2017) + Harvard Dataverse". Harvard Dataverse returns ZERO datasets for both `Gemeindeschreiberbefragung` and `Gemeindemonitoring` (searched 2026-08-04).… |
| `wikidata_single_query_unservable` | **access-route** | 31 | WDQS cannot serve one wide query over the Swiss geo-entity set: adding either an `OPTIONAL` join on P31 or the label service to the coordinate query returns HTTP 502/504 every time, including on retry. Measured entity count is now… |
| `sitg_bulk_pattern` | **access-route** | 74, 75, 76, 77, 78, 80 | The SITG URLs in the inventory are dataset portal pages. The bulk files follow an undocumented but completely regular pattern.… |
| `habitat_map_size_and_licence` | **size-correction** | 114 | Row 114 estimates 10-30 GB and flags the licence as unconfirmed. Measured on EnviDat: GeoTIFF 4.28 GB, FileGDB 13.9 GB, raster-tif ZIP 3.25 GB. The declared licence field reads "WSL Data Policy" - not a standard open licence.… |
| `swissalti3d_two_levels` | **size-correction** | 112 | Row 112 prices swissALTI3D as "hundreds of GB" without distinguishing the two published levels. Measured by tile sampling over the 43,649-tile national grid: 0.5 m ~ 439 GB (mean tile 10.1 MB), 2 m ~ 28 GB (mean tile 0.65 MB).… |
| `tier2_measured_sizes` | **size-correction** | 111, 113, 115, 120 | Measured rather than estimated, by HEAD-sampling the STAC tiles: swissSURFACE3D ~ 2.58 TB (mean tile 59 MB), swissIMAGE 10 cm ~ 1.95 TB (mean tile 45 MB), VHM ~ 6.9 GB (a single national raster per epoch, not tiled), sonBASE ~ 2.2… |

### `zh_geodaten_download_app_shell` — silent-corruption

**Inventory rows affected:** 49, 50, 54, 55, 57, 58, 116

**Finding.** Every `https://www.stadt-zuerich.ch/geodaten/download/<Layer>?format=NNNNN` URL — the download URL that data.stadt-zuerich.ch itself publishes in its CKAN resource metadata — returns the geoportal's JavaScript APPLICATION SHELL: a 27–40 KB HTML page, served with HTTP 200 and no error of any kind. A naive fetcher stores that HTML under the requested name and reports success; `Sitzbankkataster_OGD.gpkg` is then a web page. This lane hit it on all seven Zurich layers and caught it only by inspecting file sizes afterwards.

**Correction.** Use the WFS endpoint instead - `https://www.ogd.stadt-zuerich.ch/wfs/geoportal/<Layer>` with `request=GetFeature&outputFormat=GeoJSON`, feature types discoverable from GetCapabilities. Verified working for all six vector layers (7,267 benches; 42,390 luminaires; 61,247 green spaces; 188 playgrounds; tree cadastre and inventory incl. 3-D crowns). For the RASTER layer (row 116, Baumhöhen 2022 CHM) there is no WFS and no WCS (`/wcs/geoportal/...` -> 404), only WMS/WMTS - that one now needs a direct request to GIS Stadt Zürich.

### `kgs_url_points_at_fribourg` — wrong-url

**Inventory rows affected:** 16

**Finding.** `https://opendata.swiss/de/dataset/kgs-inventar` is a CANTON OF FRIBOURG PBC record ("Inventaire PBC (Fribourg)") whose four resources are all HTML links to the Fribourg geoportal. It is not the national KGS A-object inventory and carries no downloadable national data.

**Correction.** The national A-objects are the geo.admin STAC collection `ch.babs.kulturgueter`, single item, asset `kulturgueter_2056.xtf.zip` (INTERLIS, 474 KB) - acquired here.

### `statpop_stac_is_counts_only` — wrong-url

**Inventory rows affected:** 163, 164

**Finding.** Row 164 - the entry that closes ID_22 - points at opendata.swiss `bevolkerungsstatistik-einwohner`, whose only machine-readable geodata is the geo.admin collection `ch.bfs.volkszaehlung-bevoelkerungsstatistik_einwohner`. That CSV has FIVE columns (`RELI;E_KOORD;N_KOORD;NUMMER;CLASS`) - inhabitant counts per hectare and nothing else. The residence-duration and prior-residence variables are NOT in it.

**Correction.** They are in the BFS DAM bulk "Statistik der Bevölkerung und Haushalte (STATPOP), Geodaten 2024" (damId 36171301): `STATPOP2024.csv`, 82 columns, of which `BB41`-`BB46` are Anwesenheitsdauer (<1 y / 1-5 / 6-10 / >10 / seit Geburt / ohne Angabe) and `BB51`-`BB56` are Wohnort vor einem Jahr (gleiche Gemeinde / gleicher Kanton / anderer Kanton / Ausland / noch nicht geboren / nicht zuteilbar). VERIFIED against the shipped variable list. ID_22 is genuinely closed at hectare resolution.

### `bfs_geostat_needs_dam_api` — access-route

**Inventory rows affected:** 163, 165, 167, 168, 169, 170

**Finding.** No BFS GEOSTAT hectare product is exposed as a direct download resource on opendata.swiss: the CKAN resources are `.html` landing pages, and the download list on the bfs.admin.ch page is rendered client-side by a `wgl-bfs-asset-list` web component, so it is invisible to a scraper.

**Correction.** The machine route is the BFS DAM API - `https://dam-api.bfs.admin.ch/hub/api/dam/assets?title=<T>` then `.../assets/<damId>/master`. NOTE: `title` is the only filter that works; `q`, `searchText`, `text` and `fullText` are accepted and silently ignored, returning the whole 186,408-asset catalogue. Resolved this way: STATPOP 36171301, STATENT 36073031, Erreichbarkeit-2018 17704273, USPAT 32013008, Gemeindegrenzen 34367751.

### `ivs_nat_and_regloc_share_one_mdb` — duplicate

**Inventory rows affected:** 17, 18

**Finding.** The `.mdb.zip` asset of `ch.astra.ivs-nat` and of `ch.astra.ivs-reg_loc` are the SAME FILE - identical 49,914,004 bytes, identical sha256 95c98bd7e99e19bd…085f. Only the INTERLIS `.xtf` differs (13.5 MB national vs 24.6 MB regional/local).

**Correction.** Treat rows 17 and 18 as one attribute database with two geometry exports. Take the two `.xtf` files and exactly one `.mdb`; the second `.mdb` is 47.6 MB of pure duplication.

### `oereb_cadastre_host_dead` — dead-url

**Inventory rows affected:** 4

**Finding.** `https://oereb.cadastre.ch/` does not resolve (DNS NXDOMAIN), and `www.cadastre.ch/.../oereb.html` returns 404. There is no single national ÖREB bulk endpoint.

**Correction.** The working national access-point directory is the geo.admin layer `ch.swisstopo-vd.stand-oerebkataster`, harvested through the api3 MapServer `identify` endpoint: 2,297 commune records, each with ÖREB introduction status, the responsible office, postal address, telephone, e-mail and the cantonal ÖREB service URL. Acquired here as the driver table for any per-parcel extract campaign.

### `geodienste_no_bulk_url` — access-route

**Inventory rows affected:** 1, 6, 9, 11, 109

**Finding.** `https://www.geodienste.ch/downloads/av` is a human page carrying three links (two locale switches and an ATOM feed); there is no stable per-theme, per-canton bulk URL. The §5 claim that geodienste "converts 26 acquisitions into one" is true for HARMONISATION, not for fetching.

**Correction.** `https://www.geodienste.ch/info/services.json` (3.4 MB) is the machine-readable per-canton, per-theme access matrix - acquired here. Drive the per-canton package requests from it. AV bulk itself remains a per-canton request (20 free, 6 requiring Freigabe).

### `gemeindemonitoring_not_on_dataverse` — wrong-access-group

**Inventory rows affected:** 194

**Finding.** Row 194 states the waves are available via "SWISSUbase (2017) + Harvard Dataverse". Harvard Dataverse returns ZERO datasets for both `Gemeindeschreiberbefragung` and `Gemeindemonitoring` (searched 2026-08-04).

**Correction.** Reclassify as Group B only (SWISSUbase, SWITCH edu-ID + usage contract). This raises the priority of the SWISSUbase registration, which is already the highest-value Group-B item.

### `wikidata_single_query_unservable` — access-route

**Inventory rows affected:** 31

**Finding.** WDQS cannot serve one wide query over the Swiss geo-entity set: adding either an `OPTIONAL` join on P31 or the label service to the coordinate query returns HTTP 502/504 every time, including on retry. Measured entity count is now 74,886 (row 31 records 73,749).

**Correction.** Split into narrow queries joined on `?item` afterwards - acquired here as three files: 74,886 entities+coordinates, 101,805 P31 type statements, 16,861 de-Wikipedia sitelinks. The sitelink file is the input the ID_11 pageview harvest needs and did not previously exist.

### `sitg_bulk_pattern` — access-route

**Inventory rows affected:** 74, 75, 76, 77, 78, 80

**Finding.** The SITG URLs in the inventory are dataset portal pages. The bulk files follow an undocumented but completely regular pattern.

**Correction.** `https://ge.ch/sitg/geodata/SITG/OPENDATA/<LAYER_NAME>-SHP.zip` (also `-CSV.zip`, `-GDB.zip`). Verified for SIPV_ICA_ARBRE_ISOLE, OTC_MARQUAGE_REG_MOBILIER, CAD_BATIMENT_HISTO, CAD_BATI_PROJET, CAD_BATIMENT_HORSOL, GMO_CARREFOUR. Row 75's "Mobilier urbain" is published as OTC_MARQUAGE_REG_MOBILIER; the names MOBILIER_URBAIN and VDG_MOBILIER_URBAIN both 404.

### `habitat_map_size_and_licence` — size-correction

**Inventory rows affected:** 114

**Finding.** Row 114 estimates 10-30 GB and flags the licence as unconfirmed. Measured on EnviDat: GeoTIFF 4.28 GB, FileGDB 13.9 GB, raster-tif ZIP 3.25 GB. The declared licence field reads "WSL Data Policy" - not a standard open licence.

**Correction.** Take the 4.28 GB GeoTIFF, not the 13.9 GB geodatabase; the useful size is at the bottom of the estimated band, so this is affordable today. The licence confirmation (§5 Group C item 11) remains outstanding and is required before publication.

### `swissalti3d_two_levels` — size-correction

**Inventory rows affected:** 112

**Finding.** Row 112 prices swissALTI3D as "hundreds of GB" without distinguishing the two published levels. Measured by tile sampling over the 43,649-tile national grid: 0.5 m ~ 439 GB (mean tile 10.1 MB), 2 m ~ 28 GB (mean tile 0.65 MB).

**Correction.** The 2 m level is 16x cheaper, is already the level in the repo's held tile list (`geodata/ch.swisstopo.swissalti3d-IpCuIEGd.csv`), and is still far below both the perceptual scale and the h3 r6/r7 join unit. It, not 0.5 m, is the defensible national take; reserve 0.5 m for a corpus-buffer clip.

### `tier2_measured_sizes` — size-correction

**Inventory rows affected:** 111, 113, 115, 120

**Finding.** Measured rather than estimated, by HEAD-sampling the STAC tiles: swissSURFACE3D ~ 2.58 TB (mean tile 59 MB), swissIMAGE 10 cm ~ 1.95 TB (mean tile 45 MB), VHM ~ 6.9 GB (a single national raster per epoch, not tiled), sonBASE ~ 2.2 GB for all four national layers.

**Correction.** "Do not mirror swissSURFACE3D or swissIMAGE" is confirmed with numbers. VHM and sonBASE are NOT in the same class as the other three - both are comfortably affordable and are candidates for promotion to tier 1 (sonBASE with its AMBER caveat, paired with the Basel measured-Leq falsifier already acquired).

## 6. Reproduce / extend

```bash
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
$PY scripts/archive_ingestion/acquire_proxies.py --tier 1          # resumable; skips what is done
$PY scripts/archive_ingestion/acquire_proxies.py --only <id>,<id>  # single datasets
$PY scripts/archive_ingestion/acquire_proxies.py --report-only     # rebuild this file
$PY scripts/archive_ingestion/acquire_proxies.py --selftest        # offline correctness check
```

Tier 2 is never fetched by `--tier 1`. To take one deliberately: `--only <id> --allow-tier2`.
