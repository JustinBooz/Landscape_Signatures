# Highest-resolution 3-D source per canton and municipality — national register

**Rule this serves (user, 2026-09-01): the near field always takes the BEST AVAILABLE DENSITY at each place.**
The ladder in `SPATIAL_ANALYSIS_DESIGN_DRAFT.md` §2.2 resolves each scene against this register; machine-readable
form in `sources_registry.json`. Every figure below was read on the cited official page (portal, product API,
geocat record, STAC) between 2026-08-27 and 2026-09-01. "not stated" means the provider publishes no figure —
never a guess. Quotes are verbatim from the source page.

**Method note that matters:** densities frequently appear ONLY in a portal's own product API and not in geocat —
that is how a metadata-only sweep under-read Stadt Bern (30 pts/m²). Catalogue APIs (geocat `_search`,
CKAN `package_search`, STAC, portal `read_produkt` endpoints) beat keyword search for completeness.

----
## 1. Baseline — swissSURFACE3D (swisstopo), the national floor

| generation | flights | density (verbatim) | format | classes |
|---|---|---|---|---|
| gen-1 | 2017–2023 | «Mind. 5 Pkt/m², im Durchschnitt ca. 15–20 Pkt/m²» | LAS 1.2 zipped, 1 km² | 1,2,3,6,9,17 — façades merged into roofs |
| gen-2 | **2024–2029/30**, six stages (spec «mind. 10 Pulse/m²») | «Mind. 15 Pkt/m², im Durchschnitt ca. **25–40 Pkt/m²**» | **COPC LAZ 1.4** | adds 14/15 wire/tower, **26 = façades**, 27; synthetic water flagged |

Gen-2 published so far: **SZ** (2026-01-22), **SG · AR · AI · GL · FL** (2026-02-17), **SH · SZ · TG · ZG · ZH**
(2026-04-14). Per-canton status = the `ch.swisstopo.swisssurface3d.metadata` layer on map.geo.admin.ch.
Romandie acquisition ongoing. Publication lag ≈ 12 months after flight.

----
## 2. Operational table — best OPEN source per canton, and what it costs to do better

Ordered by the corpus's scene count (7,571,599 scenes; the share column is of all scenes).

| canton | scenes | share | best OPEN source today | density | denser but restricted / paid |
|---|---|---|---|---|---|
| ZH | 1,614,377 | 21.3 % | swissSURFACE3D gen-2 | 25–40 | **Strassenraum 3D** mobile mapping (all public streets + tram network, 2020, re-flown 16 Apr–31 May 2026) — internal; **4–5 cm dense-matching 3-D mesh** specified in the 2023 flight tender but unpublished |
| AG | 996,740 | 13.2 % | **AGIS LiDAR-Punktdaten 2024** | **85 pts/m²** | — |
| BE | 654,483 | 8.6 % | gen-1 (canton's own is 4 pts/m²) | 15–20 | **Stadt Bern 30 pts/m²** (open, 50 ha/order); Stadt Bern "Bilddienst" mobile mapping (laser + depth maps) restricted |
| TI | 513,966 | 6.8 % | gen-1 | 15–20 | none found (2nd pass incomplete) |
| VS | 505,994 | 6.7 % | gen-1 | 15–20 | none found (2nd pass incomplete) |
| GR | 452,198 | 6.0 % | gen-1 | 15–20 | none found (2nd pass incomplete; EnviDat SLF/WSL leads open) |
| SG | 444,695 | 5.9 % | gen-2 | 25–40 | — |
| VD | 414,294 | 5.5 % | gen-1 | 15–20 | **Cartoriviera 2024 «50 à 150 pts/m²»** (Montreux/Vevey/Villeneuve — paid, no republication); **Lausanne 2024 23.96 pts/m²** (paid) |
| SZ | 315,310 | 4.2 % | gen-2 | 25–40 | — |
| TG | 256,040 | 3.4 % | gen-2 | 25–40 | infra3D road mapping — internal only |
| LU | 238,677 | 3.2 % | **LU DOM 2024 Punktwolke** | 16 (min) | Stadt Luzern NavVis mobile/terrestrial scanning (login) |
| SO | 149,918 | 2.0 % | **SO Punktwolke LiDAR 2019** (+ 0.25 m DOM/DTM) | 16 | infra3D in Solothurn/Grenchen/Oensingen — restricted |
| ZG | 134,835 | 1.8 % | gen-2 | 25–40 | **ZugMap "3D Punktwolke" + Mesh + Supermesh** streaming since 2025 — no download, density unpublished; drone Reality-Capture non-public |
| FR | 132,345 | 1.7 % | gen-1 | 15–20 | FR 2016 cloud (contradictory density: geocat «0.5 point par m²» vs SGéo «minimale de 5 … dépasse le plus souvent 10») — no public download |
| UR | 119,256 | 1.6 % | gen-1 | 15–20 | none (verified: 1,136 WMS layers, zero elevation) |
| GE | 101,763 | 1.3 % | **SITG LiDAR 2025 / 2023** | **≥100 pts/m²** | GE mobile "LiDAR corps de rue 2012" (70 km, open, no density stated) |
| GL | 89,143 | 1.2 % | gen-2 | 25–40 | — |
| SH | 79,323 | 1.0 % | gen-2 | 25–40 | — |
| BL | 75,155 | 1.0 % | **BL LiDAR 2024** (façade class) | 16 | — |
| OW | 56,920 | 0.8 % | gen-1 | 15–20 | GIS Daten AG RGB cloud 2021 + TIN (fee); infra3D over OW cantonal roads + Sarnen/Giswil/Alpnach/Engelberg (password) |
| NE | 50,381 | 0.7 % | **neLidar2022 (COPC/STAC)** | **~120 pts/m²** | **neStreetLidar2020 «~1'200 à 5'000 pts/m²»**, 640 km of cantonal roads — on request |
| JU | 43,029 | 0.6 % | **Altimétrie JU 2022-23 LiDAR** + **2020 photogrammetric cloud** + **Haute-Sorne 2025** | «plus de 12 points»/m² | — |
| NW | 40,267 | 0.5 % | gen-1 | 15–20 | GIS Daten AG RGB cloud 2021 (fee) |
| BS | 35,299 | 0.5 % | gen-1 (grids 0.25 m) | 15–20 | raw cloud from the 2021/2024 flights not published — density unstated; **photogrammetric mesh publicly served (unverified lead)** |
| AR | 33,537 | 0.4 % | gen-2 | 25–40 | 2019 cloud (10 pts/m²) uncatalogued but licence is «frei nutzbar» — ask raum.wald@ar.ch; infra3D street imagery viewer-only |
| AI | 23,654 | 0.3 % | gen-2 | 25–40 | as AR |

**Share of scenes by best open density:** ≥85 pts/m² **15.2 %** (AG, GE, NE) · 25–40 **~38 %** (gen-2 cantons) ·
16 **6.2 %** (LU, SO, BL) · 15–20 **~40 %** (the rest). Rises toward a national 25–40 as gen-2 completes by 2030.

----
## 3. The denser layer that is NOT downloadable — mobile mapping

This is the finding that matters most for a street-level corpus: **the densest near-field geometry in Switzerland
is mobile-mapping street survey, it exists in at least eight administrations, and none of it is open.** Typical
mobile-mapping densities are hundreds to thousands of pts/m² at street level — 10–100× the best airborne data —
and it is captured from ~2 m above the kerb, i.e. almost exactly our camera geometry.

| owner | product | coverage | status | contact / route |
|---|---|---|---|---|
| Stadt Zürich | **Strassenraum 3D** (iNovitas infra3D; panorama camera «kombiniert mit einem Laserscanner») | «alle öffentlichen Strassen (ohne Autobahnen), das gesamte Tramnetz … ausgewählte Velowege und Plätze» | internal to city staff; **re-capture 16 Apr – 31 May 2026** | Geomatik + Vermessung (GeoZ) |
| Neuchâtel | **neStreetLidar2020** | ~640 km cantonal roads, ~100 m swath | «~1'200 à 5'000 pts/m²» — **on request**, not in geoshop | SITN |
| Genève | Nuages de points LiDAR corps de rue 2012 | 70 km TPG tram/trolleybus lines | **open** — density «très haute» but no figure | SITG extractor |
| Stadt Bern | **Bilddienst** — «Laserscanner, Bildsensoren … georeferenzierte Bilder mit zugehöriger Tiefenkarte» | Stadt Bern | Stufe B, restricted, on request | geoinformation@bern.ch |
| Thurgau | Kantonsstrassen 3D Roadmapping (infra3D) | cantonal roads, 2015–2025 | «nur für interne Verwendung» | Amt für Geoinformation |
| AR / AI | 3D-Strassenbilder iNovitas | cantonal road networks | viewer layers only | geoportal.ch |
| Obwalden | Strassenraumbilder Infra3D | OW cantonal roads + Sarnen, Giswil, Alpnach, Engelberg | password-protected | GIS Daten AG |
| Solothurn, Grenchen, Oensingen | Strassenbilder / infra3D | 3 municipalities | SAML login | municipal WebGIS |
| Stadt Luzern | NavVis IVION instance | not stated | login | Stadt Luzern GIS |

**ASTRA (national roads), SBB (rail corridors) and Swissgrid were not reached** — that lane died with the
cross-cutting agent. It is the largest remaining unknown, and national-road corridors are dense with our imagery.

----
## 4. Other categories

**Photogrammetric dense-matching clouds / meshes** — far rarer than expected. Confirmed: **Jura "Altimétrie JU
2020 Photogrammétrie"** (RGB, classified, free cat. A, geo.jura.ch/geo3d) — the only openly downloadable
photogrammetric cloud found. **Zug** streams a mesh + "3D Supermesh" (Altstadt Zug, HSLU Rotkreuz, Aabachstrasse),
no download. **Kanton ZH** specified a 4–5 cm mesh (SLPK + 3D Tiles) in its 2023 tender — unpublished. **Basel**
lead unverified. Explicitly absent (0 catalogue hits) in BE, SO, SG, TG, AR, AI, SH, GL. City LoD2 building models
(Zürich, Winterthur, Bern, St. Gallen, Köniz, Luzern, Zug) are vector envelopes, **not** useful ground geometry.

**Rasters ≤ 0.25 m** — **Köniz DOM 2016 «Rasterweite 20cm»** (finest found); Stadt Bern DOM/DTM 2023 «25 cm pro
Pixel»; SO DOM/DTM 2019 0.25 m; LU DOM/DTM 0.25 m; BL DTM 2024 0.25 m; BS grids 0.25 m; AG photogrammetric DOM
0.20 m (2022); GE MNT/MNS 0.2 m; NE MNT 2022 **0.10 m** and MNS 2025 0.10 m; Cartoriviera MNS 2024 **0.1 m**;
Lausanne MNT 2025 0.25 m.

**Bathymetric LiDAR** — **Bodensee "IGKB Tiefenschärfe"**: airborne laser bathymetry «etwa 12 Milliarden
Messpunkte mit bis zu **40 Einzelwerten je m²**», **CC-BY-3.0 open** via PANGAEA, but only the 3 m/10 m DGM was
released, not the cloud, and it is in German projections (EPSG:25832). **Luzern "Bathymetrie: Punktwolke,
klassifiziert"** — a real classified cloud (classes 30/31 = lakebed by multibeam / by LiDAR), zLAS 1.4, Open-By,
covering all LU lakes with NW/OW/SZ/UR + swisstopo as partners. **Bern**: Thuner-, Brienzer-, Bielersee 1 m
rasters. **Zürichsee 2020**: airborne laser bathymetry, 1 m raster only, CC0. **Zug**: Zugersee + Ägerisee
isobaths «mittels Fächerecholot und bathymetrischem LIDAR im Flachwasserbereich (< 5 m)».

**UAV / drone** — nothing openly published by any canton. Zug holds "Drohnenaufnahmen Grindel, Reality Capture"
(Stufe B, non-public); OW/NW hold per-project hazard drone models (demo webscenes only).

----
## 5. Places verified to have NOTHING beyond swissSURFACE3D

**Cantons:** SZ (map.geo.sz.ch theme tree + data.sz.ch 363 datasets), UR (geo.ur.ch WMS 1,136 layers, zero
elevation), GL (59 open datasets, CSW, models.geo.gl.ch), SH (full data.geo.sh.ch/ogd listing ≈90 files — four
0.5 m elevation files total), TG (data.tg.ch 424 datasets → contours only), GR and TI (portals mirror swisstopo
only; 2nd pass incomplete), VD canton (own products are 0.5 m rasters), VS canton (only Val d'Hérens 2011–12 at
8 pts/m²), BE canton (own cloud 4 pts/m² — coarser than federal).

**Municipalities:** all ZH municipalities except Stadt Zürich/Winterthur (unverified — agent died); Thun,
Münsingen, Worb, Belp, Meiringen, Interlaken, Lauterbrunnen, Brienz, Biel/Bienne, Olten, Biberist, Delémont,
Porrentruy, Saignelégier, Boncourt; Rapperswil-Jona, Gossau, Wil, Buchs, Quarten, Mels, Flums, Walenstadt,
Wattwil, Oberriet, Altstätten, Frauenfeld, Kreuzlingen, Romanshorn, Arbon, Amriswil, Weinfelden, Diessenhofen;
Herisau, Teufen, Urnäsch, Heiden, Appenzell, Schwende-Rüte, Gonten; all LU/ZG communes (shared cantonal portals);
Stadt Zug (no own portal).

----
## 6. Open leads — re-run when the API budget resets

1. **ASTRA / SBB / Swissgrid corridor mobile mapping** — not reached at all. Highest-value unknown.
2. **"Nyon street LiDAR, 390 pts/m², openly obtainable"** — reported by a partial agent, **NOT verified**; the
   density and the access claim both need confirmation from an official Nyon/ASIT VD page.
3. **"Basel's photogrammetric mesh is publicly served"** — reported by a partial agent, **NOT verified**; also the
   raw density of the BS 2021/2024 flights.
4. **VD/GE, VS/FR/NE, AG/BL/BS, GR/TI, ZH-municipality sweeps** — all died mid-run; their tables do not exist.
   GR/TI had found "real GR/Davos datasets on EnviDat" (SLF/WSL) — unconfirmed.
5. **AR/AI 2019 classified cloud** — licence is free; simply not catalogued. One email.
6. Kanton ZH tender options 2/4 (4–5 cm mesh) — ask GIS-ZH whether they were exercised.
7. FR 2016 density contradiction; Stadt Bern 2020 vs 2023 flights; NE 2025 density; ZugMap cloud provenance.
