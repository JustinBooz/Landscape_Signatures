# Open LiDAR point clouds in the Swiss border buffer — source inventory

Desk research only; no data downloaded. **All URLs accessed 2026-09-10.** Every factual claim carries its
source. Statements marked *(derived)* are our own arithmetic, not a source claim.

Reference point: Switzerland + Liechtenstein are covered by **swissSURFACE3D**, classified, 1 km² tiles,
LAZ + COPC, several million pts/km², free OGD, enumerable through the `data.geo.admin.ch` STAC API
([swisstopo](https://www.swisstopo.admin.ch/en/height-model-swisssurface3d),
[STAC API](https://data.geo.admin.ch/api/stac/static/spec/v1/api.html)).

---

## Germany

### Bavaria — LDBV "Laserdaten" ✅ machine-enumerable
- Classified airborne point cloud, statewide; **≥1 pt/m² pre-2012, ≥4 pts/m² from 2012**; **LAZ**,
  **1 km × 1 km** tiles, up to ~1 GB/tile; **EPSG:25832** (ETRS89/UTM32), NHN heights
  ([OpenData Laserdaten](https://geodaten.bayern.de/opengeodata/OpenDataDetail.html?pn=laserdaten),
  [Lidarvisor guide](https://lidarvisor.com/download-bavaria-germany-lidar/)).
- **Licence CC BY 4.0**, commercial use allowed
  ([Nutzungsbedingungen](https://www.geodaten.bayern.de/odd/m/3/html/nutzungsbedingungen.html)).
- **No account/registration**; single-tile download or **Massendownload via Metalink (.meta4)**, pattern
  `https://geodaten.bayern.de/odd/a/<product>/<variant>/meta/metalink/<code>.meta4`, fetched with
  `aria2c --follow-metalink`
  ([metalink/aria2c note](https://www.geodaten.bayern.de/odd/m/3/pdf/metalink_aria2c.pdf),
  [pattern examples](https://github.com/mueckl/opendata_bayern_download)). Polygon selection is supported in
  the portal UI, which emits the metalink. No documented rate limit.
- Caveat: Bavaria touches Switzerland only across Lake Constance — marginal for the buffer *(derived)*.

### Baden-Württemberg — LGL ALS_3 ⚠️ order-by-email, not open download
- **≥8 pts/m²**, 7 classes (ground/buildings/vegetation/…), intensity retained; **LAS/LAZ** (also XYZ);
  ETRS89/UTM, DHHN2016; campaign **2022–2029**, partial coverage
  ([ALS_3](https://www.lgl-bw.de/Produkte/3D-Produkte/Laserscandaten/ALS_3/index.html)).
- Same page: orders by e-mail to `geodaten@lgl.bwl.de` with a **service fee from €60 + VAT**, area given as
  UTM coordinates / shapefile / tile IDs.
- The **Open GeoData Portal** carries DGM/DOM rasters, LoD2, DOP20 etc. as ZIP downloads under
  **Datenlizenz Deutschland – Namensnennung 2.0** — the raw point cloud is *not* listed there
  ([LGL Open Data](https://www.lgl-bw.de/Produkte/Open-Data/index.html),
  [portal](https://opengeodata.lgl-bw.de/)). **Portal/e-mail only → not scriptable.** This is the highest-density
  German source next to Schaffhausen/Basel/Bodensee and the main access obstacle.

## France — IGN LiDAR HD ✅ best source overall
- **≥10 pulses/m²** (5/m² above 3,200 m), 11 classes: ground, low/medium/high vegetation, buildings, water,
  bridge deck, unclassified, permanent above-ground, virtual, misc.
  ([cartes.gouv.fr product doc](https://ignf.github.io/cartes.gouv.fr-documentation/fr/partenaires/ign/observations-regulieres-territoire/relief/nuages-points-lidar-hd/)).
- **1 km × 1 km** tiles, **COPC.LAZ**, ~200 MB/tile (100–500 MB), **Lambert-93 (EPSG:2154)** + IGN69 vertical;
  filenames `LHD_F<dep>_<X>_<Y>_PTS_LAMB93_IGN69.copc.laz`
  ([Topolia](https://topolia.fr/articles/lidar-hd-ign/)).
- **Licence Etalab 2.0**, commercial use allowed, attribution "IGN – Programme LiDAR HD" (same source);
  dataset also on [data.gouv.fr](https://www.data.gouv.fr/datasets/nuages-de-points-lidar-hd).
- **Enumeration:** WFS `https://data.geopf.fr/wfs/ows`, layer `IGNF_NUAGES-DE-POINTS-LIDAR-HD:dalle`
  (successor to `IGNF_LIDAR-HD_TA:nuage-dalle`, deprecated 2025-11-22); files served from
  `https://data.geopf.fr/telechargement/download/LiDARHD-NUALID/<delivery>/<file>.copc.laz`
  ([GeoRezo thread on the new interfaces](https://georezo.net/forum/viewtopic.php?pid=373849)). A community
  **STAC catalogue** mirrors the tile index at
  [browser.stac.teledetection.fr/collections/lidarhd](https://lidar.pages-forge.inrae.fr/lidarHD/articles/lidarHD.html);
  an R package `lidarHD` wraps bbox → tile-list → download
  ([lidarHD](https://lidar.pages-forge.inrae.fr/lidarHD/)). Standard WFS paging applies; no published rate limit.
- **Border coverage:** Ain and Haute-Savoie were in the earliest blocks; Jura/Doubs (Franche-Comté) in a later
  phase; ~80 % of metropolitan France done end-2025, full coverage planned end-2026 — check
  `macarte.ign.fr/carte/mThSup/diffusionMNxLiDARHD` before a run
  ([IGN programme](https://www.ign.fr/institut/programme-lidar-hd-vers-une-nouvelle-cartographie-3d-du-territoire),
  [Franche-Comté acquisitions](https://ideo.ternum-bfc.fr/actualites/programme-national-lidar-hd-premieres-acquisitions-en-franche-comte)).

## Italy

- **Lombardy** ⚠️ **request-only.** LiDAR held as `.asc/.xyz/.grd`; tiles identified in the "Copertura rilievi
  LiDAR" service, then requested by **PEC e-mail** (`territorio_sistemiverdi@pec.regione.lombardia.it`) — free
  but not downloadable from the geoportal
  ([Geoportale distribution page](https://www.geoportale.regione.lombardia.it/consultazione-e-distribuzione)).
  Effectively **raster/derived, portal-only**.
- **Piedmont** ⚠️ rasters only. Geoportal/IGR data are open (CC BY), but the best elevation product is a **5 m
  DTM from the 2009–2011 ICE flights**; no point-cloud download found
  ([IGR download service](https://geoportale.igr.piemonte.it/cms/servizi/servizi-di-scarico/16-dati-in-scarico),
  [Geoportale Piemonte](https://www.geoportale.piemonte.it/)).
- **Aosta Valley** ⚠️ rasters only. Open-data cartography, but LiDAR products listed are DTM / DSM-first /
  DSM-last / intensity from the ministry's PST-A 2005 & 2008 flights
  ([VdA open data](https://geoportale.regione.vda.it/informazioni/open-data/),
  [DTM download](https://geoportale.regione.vda.it/download/dtm/)).
- **South Tyrol / Bolzano** ✅ point cloud, portal-driven. "Solar Tirol" **2013** ALS; **LAS** point cloud plus
  2.5 m DTM/DSM; ETRS89 with geoid heights; specified density ≥4 pts per 2.5×2.5 m in mapped areas, ≥8 per
  5×5 m below 2,000 m, ≥3 per 5×5 m above
  ([Digitale Höhenmodelle](https://natur-raum.provinz.bz.it/de/digitale-hohenmodelle)). **Licence CC0 1.0**;
  download through the GeoKatalog/MapView ([mapview.civis.bz.it](https://mapview.civis.bz.it/)); the tile
  coverage index is exposed as **WMS/WFS**
  ([coverage dataset](https://data.civis.bz.it/dataset/copertura-nuvola-lidar-solar-tirol-2013)) — so tiles can be
  *listed* by WFS even though the download itself is a portal form.
- **Trentino** ✅ but outside the buffer (no Swiss border) *(derived)*. LiDAR PAT 2014 + 2018 flights,
  **~4 pts/m²**, **raw .LAZ** plus DTM/DSM, **CC BY 4.0**, published at
  [siat.provincia.tn.it/stem](https://siat.provincia.tn.it/stem/); a plain directory index exists
  ([stemdata](https://siatservices.provincia.tn.it/stemdata/2014_lidar_dtm_asc/)).

## Austria

- **Tirol** ⚠️ point cloud is fee-based. 2nd full ALS survey **2017–2023**, **≥8 pts/m²** ground-point density,
  classified; **EPSG:31254** (MGI Austria GK West). Free downloads cover **only rasters** (50 cm / 1 m GeoTIFF,
  1 m XYZ, DXF contours) via [tirol.gv.at/als](https://www.tirol.gv.at/als) and data.gv.at; **classified LAS/LAZ
  point clouds cost €86.09/hour** processing via `geodatenbestellung@tirol.gv.at`
  ([Laserscandaten](https://www.tirol.gv.at/sicherheit/geoinformation/geodaten-tiris/laserscandaten/)).
- **Vorarlberg** ⚠️ rasters only. 4th laser-scanning campaign **2023**, published as a **50 cm COG-GeoTIFF
  terrain model**, EPSG:31254, under the Vorarlberg OGD terms of use — no point cloud in the OGD catalogue
  ([dataset record](https://vogis.cnv.at/geonetwork/srv/api/records/bd8bc975-a1e9-4374-811f-5773c7a84e33),
  [catalogue](https://www.data.gv.at/katalog/dataset/laserscanning-dhm-vorarlberg)).

## Liechtenstein ✅ already solved
Covered by **swissSURFACE3D** — swisstopo's 2024 campaign explicitly includes the Principality, and FL data
were released in the January 2026 update; same free OGD terms, LAZ/COPC, same STAC access as Switzerland
([swisstopo LiDAR acquisition](https://www.swisstopo.admin.ch/en/lidar-data-swisstopo),
[Jan 2026 update](https://www.swisstopo.admin.ch/de/hoehenmodell-swisssurface3d-update-20260122)). The national
[geodata portal](https://geodaten.llv.li/) also hosts a LiDAR 2018 viewer. **No separate ingest needed** —
extend the swisstopo STAC bbox.

---

## Ranking

| Source | Density | Programmatic bulk access | Verdict |
|---|---|---|---|
| France IGN LiDAR HD | ≥10 pts/m² | ✅ WFS + STAC + direct COPC URLs | **Ingest first** |
| Liechtenstein (swissSURFACE3D) | several M pts/km² | ✅ STAC (existing code path) | Free extension |
| Bavaria LDBV | ≥4 pts/m² | ✅ Metalink, no registration | Easy, but tiny border share |
| South Tyrol | ~4 pts/m² eq. (2013) | ◐ WFS index, portal download | Scriptable with effort |
| Baden-Württemberg ALS_3 | ≥8 pts/m² | ❌ e-mail order, ≥€60 fee | High value, manual |
| Tirol | ≥8 pts/m² | ❌ €86.09/h for LAS/LAZ | Rasters only if free |
| Lombardy | n/a | ❌ PEC request, rasters | Portal-only |
| Piedmont / Aosta | n/a | ❌ 5 m / 1 m DTM only | No point cloud |
| Vorarlberg | n/a | ❌ 50 cm raster only | No point cloud |

**Volume expectation** *(derived)*: the Swiss land border is ≈1,900 km, so an outward strip is ≈19,000 km²
(10 km) to ≈38,000 km² (20 km). Using IGN's ~200 MB/km² and Bavaria's ~1 GB/km² tile sizes (sources above),
the **French share alone** (~570 km of border) is ≈1.1 TB at 10 km and ≈2.3 TB at 20 km; a full openly
downloadable buffer (France + Bavaria + South Tyrol + FL) plausibly lands at **2–5 TB**. Store on an ext4
volume, not DISK_1.
