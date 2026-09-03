> **ARCHIVED 2026-09-02** — superseded; kept for the record, NOT a live document. Current state: [`v2/README.md`](../README.md) · decisions: [`v2/DECISIONS.md`](../DECISIONS.md) · future work: [`v2/FUTURE_WORK.md`](../FUTURE_WORK.md).

# Urban Portrait layer memo — ETH Studio Basel typology as a second external validation layer

**Date:** 2026-07-31 · **Status:** research memo (no pipeline changes; nothing run)
**Question:** can the five urbanization typologies from *Die Schweiz — ein städtebauliches Porträt* (ETH Studio Basel: Diener, Herzog, Meili, de Meuron, Schmid, 2005/2006) — Metropolitan Regions, City Networks (Städtenetze), Quiet Zones (Stille Zonen), Alpine Resorts, Alpine Fallow Lands (Alpine Brachen) — be added as a second external validation layer next to the STL?

---

## Verdict (up front)

**RECONSTRUCTABLE WITH MODEST EFFORT (~2–4 focused days), from an unusually good source.**
No ready-made GIS vector layer of the Studio Basel zones exists anywhere findable (checked: ETH open-access site, ETH Studio Basel web archive, opendata.swiss, Zenodo/GitHub/OSF-adjacent search, derivative literature). **BUT** the founders released the project open access in 2024, and the release includes the *Thesenkarte* itself — **"Switzerland's Urban Potential: A Thesis Map" — as a born-digital, pure-VECTOR PDF (InDesign/PDF-X-3, zero embedded raster images), 1:500,000, with a lat/lon graticule frame, scale bar, national border, and the five classes as flat, color-separable fill polygons (6–51 paths per class).** This is as close to the original artwork as one can get without the studio's project files; extraction is a solved-shaped problem, not archaeology.

- Source of record: `https://studiobasel.ethz.ch/assets/downloads/UrbanPotential_CC-BY-NC-ND.pdf` (2.9 MB, 5 pages: p1/p5 covers, p2/p3 legend sheets, **p4 = the map**), linked from the official open-access publication page https://studiobasel.ethz.ch/publication/die-schweiz-ein-stadtebauliches-portrait. License **CC BY-NC-ND** (in the filename and on the page) — see Licensing below; the ND clause shapes *publication*, not internal analysis.
- Verified this session (downloaded + inspected): `pdfimages -list` → no rasters; SVG export via `pdftocairo` → 5,103 paths; the five legend classes map to distinct flat fills: metropolitan pink ≈ rgb(251,206,221) (6 paths), networks-of-cities orange ≈ rgb(251,203,181) (13), quiet-zone green ≈ rgb(203,219,198)/(206,223,188) (2+7), alpine-fallow taupe ≈ rgb(218,201,190) (8), alpine-resort light blue ≈ rgb(206,222,244) (51); lakes dark blue ≈ rgb(68,110,144). Legend page confirms exactly the five class names. Map dated "© ETH Studio Basel, 2005".
- **Fallback layers are NOT needed for feasibility**, but one official cousin (BFS Gemeindetypologie 2012 / Stadt-Land-Typologie) is recommended as a cheap *companion* layer regardless, because it is commune-exact and license-free (see §3).

Caveat to the task premise: the Thesenkarte is **not commune-granular**. The zones are deliberately drawn as soft-edged freeform "amoebas" that ignore commune and even national borders (blobs reach Milan, Mulhouse, Freiburg i.Br.). The **faithful reconstruction is the freeform polygons**; commune snapping is a *derived* secondary operationalization, useful as a robustness variant, not "the honest reconstruction." No published commune-to-zone list exists (checked the derivative economics literature, e.g. Frey/CREMA 2010, which discusses but never tabulates the zones: https://www.crema-research.ch/wp-content/uploads/2022/01/alpine-brachen-und-oekonomische-perspektiven-der-alpen.pdf).

---

## 1. Digital availability — what exists and what does not

**Exists:**
- **Official open-access vector PDF of the Thesis Map** (the find; details above). The open-access site (https://studiobasel.ethz.ch/) lists 21 publications including *Switzerland: An Urban Portrait* (2006), *Territory* (2016), *The Inevitable Specificity of Cities* (2014). The Urban Portrait publication page offers exactly one download: the Vol. 4 thesis map PDF. Release announced 2024 by the five founders (NSL announcement: https://www.nsl.ethz.ch/open-access-eth-studio-basel/ ; e-flux announcement exists at https://www.e-flux.com/announcements/604204/open-access-eth-studio-basel but is 403-walled to bots).
- The **ETH Studio Basel web archive** (https://archive.arch.ethz.ch/studio-basel/, indexed via https://planetaryurbanisation.ethz.ch/page/archive) — project pages for "Switzerland: An Urban Portrait", access currently **restricted to the ETH network**; no indication of GIS data; contact route via https://planetaryurbanisation.ethz.ch/page/contact.
- Book metadata / reviews confirming the map annex ("Urbane Potenziale der Schweiz. Eine Thesenkarte", five region types): Birkhäuser https://birkhauser.com/books/9783764376611 ; De Gruyter chapter pages per zone (e.g. Stille Zonen https://www.degruyterbrill.com/document/doi/10.1515/9783764376611.737/html , Alpine Brachen https://www.degruyterbrill.com/document/doi/10.1515/9783764376611.929/html ) ; NSL project page https://www.nsl.ethz.ch/en/die-schweiz-ein-staedtebauliches-portrait/ ; redrawn figure in later literature, e.g. "Urbane Schweiz" (Abb. 2 Thesenkarte) https://www.researchgate.net/publication/321724198_Urbane_Schweiz_Urbanistische_Konzepte_fur_die_Schweiz_von_1930_bis_heute .

**Does not exist (as far as findable):**
- No shapefile/GeoJSON on opendata.swiss (search + ARE org page: https://opendata.swiss/de/organization/bundesamt-fur-raumentwicklung-are — the typology was academic, never adopted as an official geodataset).
- No Zenodo/GitHub digitization; generic Swiss-geodata repos only (e.g. https://github.com/interactivethings/swiss-maps).
- No commune-to-zone table in the derivative literature (Frey/CREMA 2010 op. cit. describes the five types and the Alpine Brachen debate — "Wort des Jahres" controversy — but assigns no communes).
- ETH Research Collection / e-rara: nothing beyond the open-access site itself.
- Unknown: whether the studio's original Illustrator/GIS artwork survives in the gta/ETH archive. Worth one email (contact page above) — it could short-circuit georeferencing entirely, and permission questions could be settled in the same thread.

---

## 2. Reconstruction design (primary path)

Target artifact: `geodata/urban_portrait/urban_portrait_zones.gpkg` (EPSG:2056), one multipolygon per class + a categorical rasterizable layer, plus a `zone_boundary_dist_m` helper for buffer sensitivity. Effort: **~2–4 days total** including QA.

1. **Extract vectors** — `pdftocairo -svg` page 4; parse `<path>` elements; keep the five class palettes (above). Flatten Béziers → shapely polygons. The PDF flattener split overlaps (metro drawn over network corridors) into composite-tint shapes; resolve by the **raster cross-check**: render page 4 at 600 dpi (≈21 m ground px at 1:500k), nearest-palette classify incl. composite tints, morphological cleanup, polygonize, and diff against the vector extraction. Overlap regions become multi-membership (metro AND network), mirroring how s12 already treats the STL overlays as boolean flags.
2. **Georeference** — two-stage: (a) affine fit on the graticule tick intersections printed in the map frame (degree labels are visible along all four edges); (b) refine with an ICP/least-squares fit of the map's lake polygons (dark blue: Léman, Bodensee, Lago Maggiore…) and the national border against TLM3D/swissBOUNDARIES3D in EPSG:2056. Expected registration residual ~100–300 m.
3. **Clip to CH** — zones deliberately cross the border (Milan/Mulhouse/Freiburg blobs); all our frames are inside-CH by contract, so clip with the same `_ch_geom` convention the webapp build uses.
4. **Uncertainty budget** — linework ≈0.5–1 mm at 1:500,000 = 250–500 m; the *intentional* soft-edge generalization of the amoebas dominates: treat boundary uncertainty as **±2–5 km**. Consequence for testing: report headline stats on the full join AND on a boundary-eroded subset (drop points within 2 km / 5 km of any zone edge); if verdicts move, say so.
5. **Commune-majority variant (secondary)** — majority-area assignment of each commune to a zone (or 'none'), using swissBOUNDARIES3D (open, swisstopo, on opendata.swiss: https://opendata.swiss/en/dataset?keywords_en=administrative-units) — optionally the 2005 commune state via the BFS historicized commune directory. This is a *robustness re-expression*, not the reconstruction of record (the original refuses administrative boundaries by design — that refusal is part of its thesis).
6. **QA** — render the reconstructed layer over the original PDF raster; class-area shares vs visual check; spot-check named places from the book (Napf/Entlebuch = Stille Zone, St. Moritz/Davos/Zermatt = Resorts, Gotthard flanks = Brachen, Mittelland corridors = Städtenetze).
7. **White areas** = assigned to no zone → `up_zone = none` (analogous to `TYP_NR = -1` outside STL polygons in s12b).

Re-download command (source is stable, official):
`curl -L -o geodata/urban_portrait/UrbanPotential_CC-BY-NC-ND.pdf https://studiobasel.ethz.ch/assets/downloads/UrbanPotential_CC-BY-NC-ND.pdf`
(A verified copy from this session sits in the session scratchpad only — ephemeral; re-fetch into `geodata/urban_portrait/` when the lane starts. Storing the unmodified PDF locally is plain reproduction for research use — unproblematic under CC BY-NC-ND.)

---

## 3. Fallback / companion official typologies (one paragraph each)

- **BFS Gemeindetypologie 2012 (9/25 classes) + Stadt/Land-Typologie 2012 (3 classes)** — commune-exact, free, current; density/size/accessibility decision tree, the 25-class tier adds socio-economic criteria including touristic rural communes. Conceptually the **closest official cousin**: it separates an urban gradient AND flags alpine-touristic communes, so it can proxy Metro/Network vs Quiet vs Resort — but it has no *Alpine Brachen* concept (abandonment/decline is not a class) and it is a statistical snapshot, not a thesis about urbanization *processes*. BFS page: https://www.bfs.admin.ch/bfs/de/home/statistiken/raum-umwelt/nomenklaturen/gemtyp.html ; opendata.swiss: https://opendata.swiss/de/dataset/gemeindetypologie-2012 ; commune correspondence tables via the BFS Raumgliederungen application (agvchapp).
- **BFS Raum mit städtischem Charakter 2012** — agglomeration definition (morphological density + functional commuting); covers only the urban half of the Portrait (metro cores, agglo belts, multi-oriented communes); nothing alpine, nothing about quiet/fallow. Useful as a sharper Metro/Network operationalization if the Portrait's urban blobs prove too fuzzy. https://www.bfs.admin.ch/bfs/de/home/statistiken/raum-umwelt/nomenklaturen/rmstch.html
- **ARE typologies (Gemeindetypologie ARE / Raumtypen)** — planning-oriented; includes peripheral-rural and alpine-tourist-center types, i.e. it *does* carve the alpine space in a Portrait-like direction. Exact current dataset naming on opendata.swiss needs a lookup pass (the obvious slugs 404/500 at the moment; org page: https://opendata.swiss/de/organization/bundesamt-fur-raumentwicklung-are ; context: https://regiosuisse.ch/en/news/neue-gemeinde-und-stadtland-typologie-bfs ).
- **DEGURBA (Eurostat degree of urbanisation)** — 3 grid-derived classes at commune level, mapped for CH by BFS (e.g. https://www.atlas.bfs.admin.ch/maps/13/map/mapIdOnly/24185_de.html ; GISCO: https://ec.europa.eu/eurostat/de/web/gisco/geodata/population-distribution/degree-urbanisation ). Internationally comparable but conceptually farthest — pure population-density morphology, blind to everything that makes the Portrait interesting (tourism, abandonment, quiet).

Recommendation: build the Portrait layer (the point of the exercise) **and** join Gemeindetypologie 2012 as a cheap commune-exact companion — it doubles as an external anchor for validating the reconstruction (e.g. Resort blobs should over-cover alpine-touristic communes).

---

## 4. Test design — how the layer enters the existing machinery

The layer drops into the s12 → s12b → s20 template with almost no new statistical machinery (all primitives exist in `graph_pipeline/rigor.py`):

- **s12-style point join** (`graph_pipeline/s12_external.py` pattern): chunked sjoin of all frames (EPSG:2056) → sidecar `urban_portrait_point_validation.parquet` with `up_zone` (categorical incl. `none`) + five boolean membership flags (overlaps preserved, exactly like s12's touristic/naturnahe/lake overlays). Join on `image_uid` under v2 (B20 contract), `validate='1:1'`.
- **s12b-style chance-aware enrichment** (`s12b_stl_enrichment.py` pattern): per-cluster dominant-zone purity vs the **coverage marginal** (five classes with wildly unequal coverage — Mapillary coverage is itself urban-biased, so the marginal correction is doing real work here), `enrichment`, `log2_enrichment`, `binom_p` → BH-FDR `binom_q`, `entropy_gap_bits`, plus global chance-corrected **AMI(clustering, up_zone)**, reported next to AMI(clustering, STL).
- **s20-style concordance battery** (`s20_stl_concordance.py` pattern): C1 AMI-vs-representation-scale curve; C2 zone-separability η²(r) in the s18 global frame; C3 full-data kNN same-zone purity; C4 s16 perceptual-edge cells vs zone boundaries under the pre-registered **cell-mosaic permutation null** (both fields are spatially autocorrelated — i.i.d. shuffles would flatter us; the existing 10 km torus-shift null transfers unchanged); C5 localizability stratified by zone.
- **The genuinely new test — conditional-on-STL enrichment:** stratify the zone enrichment *within* STL type (and vice versa). STL encodes **landscape form** (physiography/land cover); the Portrait encodes **urbanization process** (metropolitanization, networking, quiescence, touristic intensification, abandonment). The sharpest single contrast the STL cannot deliver: **Alpine Resorts vs Alpine Fallow Lands** — near-identical physiography/STL types, opposite process trajectories. If the visual field separates them (per-axis distributions, cluster enrichment, kNN purity) *within matched STL strata*, the embedding carries urbanization-process signal beyond landscape form — an independent validation axis, not a re-measurement of STL concordance. Second contrast: Stille Zonen vs Städtenetze within Mittelland/Jura STL types (same landform, different process intensity).
- **Robustness knobs, pre-registered before the join runs** (new `config/urban_portrait_prereg.yaml`, following `ws1_preregistration.yaml` / `stats_extension_preregistration.yaml` practice): boundary-erosion at 0/2/5 km; freeform vs commune-majority layer variant; overlap precedence vs multi-membership; `none`-class in/out. Register the expectation direction (e.g. Metro/Network positive enrichment for built-up axes; Resort vs Brache separation) — this layer is confirmatory, so state the hypotheses first.
- Framing language (per the reporting convention): the layer *tests correspondence*; communities/axes are never "explained by" the Portrait. Disagreements are findings — e.g. a visually coherent community spanning Resort AND Brache zones would itself say something about what street-level appearance does and does not encode about economic trajectory.

Standalone step (NOT in `run_pipeline.STEPS`), v2-era: run after the v2 rebuild's s12 equivalent lands; do not touch the frozen v1 outputs.

---

## 5. Licensing / attribution

- **The map PDF is CC BY-NC-ND** (stated on the official publication page; encoded in the asset filename). Under BY-NC-ND 4.0: verbatim non-commercial sharing with attribution is allowed; **producing an adaptation is allowed, but *sharing* the adaptation is not**.
- Consequences, in increasing order of exposure:
  1. **Internal reconstruction + analysis: fine.** Making the derived GIS layer and computing statistics is private adaptation + use of the underlying facts/ideas.
  2. **Publishing the *statistics* (enrichment tables, AMI, η² curves) in papers or on the public site: fine.** Facts and analysis results are not the map's protected expression; standard scholarly citation of the work applies (Swiss URG citation right also covers reproducing the map *unmodified* as a cited figure in scholarly context).
  3. **Showing the unmodified map (or a page of the PDF) on the site with attribution: permitted** (BY-NC-ND verbatim sharing; the project site is non-commercial).
  4. **Publishing the reconstructed polygon layer itself (download or as a rendered webapp overlay): NOT permitted without permission** — that is sharing an adaptation (ND). A commune-level schematic "inspired by" the classification sits in a gray zone (idea-expression dichotomy: the five-type *concept* is not protectable, the specific cartographic delineation arguably is); treat it as an adaptation and ask.
- **Recommended resolution: one email** via the planetary-urbanisation contact page (https://planetaryurbanisation.ethz.ch/page/contact) to ETH/gta + the Studio Basel founders' open-access initiative, asking (a) whether original vector/GIS artwork of the Thesenkarte survives, and (b) for permission to display a derived vector layer on the project's non-commercial research site with attribution. The founders open-accessed the whole corpus in 2024 — the request aligns with their stated intent, and a yes upgrades everything in §4 from "statistics only" to "full overlay plate."
- Attribution string (any use): *"Urbanization typology after: ETH Studio Basel — R. Diener, J. Herzog, M. Meili, P. de Meuron, Ch. Schmid, 'Die Schweiz — ein städtebauliches Porträt' / 'Switzerland: An Urban Portrait', Birkhäuser 2005/2006; thesis map © ETH Studio Basel 2005, CC BY-NC-ND, via studiobasel.ethz.ch. Zone layer reconstructed for research validation; boundary uncertainty ±2–5 km."*

---

## 6. Concrete next actions

1. `mkdir geodata/urban_portrait/` + re-download the PDF (command in §2) — 15 min. *(Not done: repo read-only for this memo.)*
2. Send the ETH/gta email (artwork? permission?) — unblocks the publication tier while the build proceeds.
3. Write `scripts/one_off/build_urban_portrait_layer.py` (extract → georef → clip → GPKG + QA overlay PNG) — 1–2 days.
4. Join Gemeindetypologie 2012 commune table as companion/validation anchor — 0.5 day.
5. Pre-register `config/urban_portrait_prereg.yaml` (hypotheses + robustness grid) BEFORE any join runs.
6. Implement `s12c_urban_portrait.py` + extend the s20-style battery (template reuse) — 0.5–1 day; schedule after v2's external-validation stage lands.

## Sources

- Open-access publication page (download + license): https://studiobasel.ethz.ch/publication/die-schweiz-ein-stadtebauliches-portrait
- The thesis-map vector PDF: https://studiobasel.ethz.ch/assets/downloads/UrbanPotential_CC-BY-NC-ND.pdf
- Open-access portal: https://studiobasel.ethz.ch/ · NSL announcement (2024, founders): https://www.nsl.ethz.ch/open-access-eth-studio-basel/ · e-flux announcement: https://www.e-flux.com/announcements/604204/open-access-eth-studio-basel
- Studio Basel archive (ETH-restricted) + contact: https://planetaryurbanisation.ethz.ch/page/archive · https://archive.arch.ethz.ch/studio-basel/publications/books/switzerland-an-urban-portrait.html
- Book/typology descriptions: https://birkhauser.com/books/9783764376611 · https://www.nsl.ethz.ch/en/die-schweiz-ein-staedtebauliches-portrait/ · De Gruyter zone chapters: https://www.degruyterbrill.com/document/doi/10.1515/9783764376611.737/html (Stille Zonen), https://www.degruyterbrill.com/document/doi/10.1515/9783764376611.929/html (Alpine Brachen), https://www.degruyterbrill.com/document/doi/10.1515/9783764376611.899/html (Alpine Resorts)
- Derivative literature (no commune list, confirms debate + five types): Frey, R. L. (2010), *Alpine Brachen und ökonomische Perspektiven der Alpen*, CREMA 2010-04: https://www.crema-research.ch/wp-content/uploads/2022/01/alpine-brachen-und-oekonomische-perspektiven-der-alpen.pdf · redrawn Thesenkarte figure: https://www.researchgate.net/publication/321724198_Urbane_Schweiz_Urbanistische_Konzepte_fur_die_Schweiz_von_1930_bis_heute
- Fallback typologies: https://www.bfs.admin.ch/bfs/de/home/statistiken/raum-umwelt/nomenklaturen/gemtyp.html · https://opendata.swiss/de/dataset/gemeindetypologie-2012 · https://www.bfs.admin.ch/bfs/de/home/statistiken/raum-umwelt/nomenklaturen/rmstch.html · https://opendata.swiss/de/organization/bundesamt-fur-raumentwicklung-are · https://regiosuisse.ch/en/news/neue-gemeinde-und-stadtland-typologie-bfs · DEGURBA: https://ec.europa.eu/eurostat/de/web/gisco/geodata/population-distribution/degree-urbanisation · https://www.atlas.bfs.admin.ch/maps/13/map/mapIdOnly/24185_de.html
- Internal test-design templates: `graph_pipeline/s12_external.py`, `graph_pipeline/s12b_stl_enrichment.py`, `graph_pipeline/s20_stl_concordance.py`, `graph_pipeline/rigor.py`, `config/ws1_preregistration.yaml`
