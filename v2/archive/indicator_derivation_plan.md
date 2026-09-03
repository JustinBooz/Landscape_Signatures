> **ARCHIVED 2026-09-02** — superseded; kept for the record, NOT a live document. Current state: [`v2/README.md`](../README.md) · decisions: [`v2/DECISIONS.md`](../DECISIONS.md) · future work: [`v2/FUTURE_WORK.md`](../FUTURE_WORK.md).

# Indicator derivation plan — how each of the 31 Rodewald indicators gets measured
Registered 2026-08-04. Sources: `config/legc_vocabulary.yaml` (the indicators),
`v2/swiss_spatial_data_inventory.md` §3 (proxies, resolutions, circularity),
`v2/ANALYSIS_REFRAME.md` §5b (the instruments), `v2/design_indicator_proxies.md` (test design).

## 0. The three-layer structure

```
CONSTRUCTS   31 Rodewald indicators           <- what we want to say something about
     ^
FEATURES     observable image content         <- Leg-C probes; the 44 retired physical terms
     ^                                            live HERE, not as constructs
MEASUREMENTS embedding geometry + proxies     <- s25/s26/s15/s16/s19/axes; external data
```
The 44 invented terms (`legc_vocabulary_INVENTED_SUPERSEDED.yaml`) are NOT discarded: as
FEATURES (timber façade, conifer stand, retaining wall, fog, scree…) they are inputs to several
constructs. They were only wrong as an answer to "what makes a place".

**Triangulation is the design.** Most indicators now have BOTH an image-derived route and a
causally independent external proxy; several also have the parallel human-coding study. Where two
independent modalities agree, the construct is supported; where they diverge, the divergence is
localized and reported — that is a result, not a failure.

## 1. Image/embedding-derived — the instrument routes

`SPEC` = `s26_local_spectrum` · `EXT` = `s25_multi_extremity` · `AX` = v2-refit axis atlas ·
`LOC` = `s15` localizability · `GRAD` = `s16` gradient field · `GEO` = `s07n` geodesics ·
`UNIT` = `s19/s19x` unit geometry · `LEGC` = patch-probe activations · `VLM` = Legs A/B captions.

| ID | indicator | primary image route | how it is computed | independent proxy (concordance test) |
|---|---|---|---|---|
| ID_01 | Landscape coherence | SPEC + AX | within-unit dispersion of embeddings and of axis scores — LOW dispersion = coherent; report as a continuous field, never thresholded | swissBUILDINGS3D volume/roof-form homogeneity + GWR age/use mix |
| ID_02 | Complexity / diversity | **SPEC (direct)** | the local eigenvalue decay profile IS this construct measured geometrically: effective rank / decay exponent per unit. **The convergence with the perception-theory definition is itself a finding to test, not to assume** | WSL Habitat Map 1 m class entropy |
| ID_03 | Topography | proxy-primary | image route weak (a slope is not reliably readable from one frame) → AX loadings reported as secondary only | swissALTI3D 0.5 m derivatives (slope, curvature, TPI, relief energy, viewshed) |
| ID_04 | Nature-related elements | LEGC | vegetation-feature probes (conifer/broadleaf/meadow/hedgerow…) aggregated per unit | VHM 1 m + Habitat Map 1 m; per-tree cadastres (GE/ZH/BS) for the fine test |
| ID_05 | Objective rarity | **EXT + SPEC** | rarity = low local density in embedding space + high multi-extremity, both vs the registered null. Chance-corrected by construction | computed Habitat-class / swissNAMES3D type-profile rarity. **Never** BLN/STL/ISOS — those are *designated* rarity, i.e. the thing to test against |
| ID_06 | Scale | LEGC + proxy | apparent-size features are unreliable monocularly; report image route as secondary | swissBUILDINGS3D heights/volumes + GWR storeys + VHM enclosure scale |
| ID_07 | Openness / enclosure | **LEGC (strong)** | sky-fraction and horizon-visibility from PATCH tokens (spatially resolved, which CLS cannot give) | swissSURFACE3D sky-view factor + viewshed; city CHMs for validation |
| ID_08 | Atmosphere / ambience | **VLM (only route)** | the integrated, non-decomposable felt impression is precisely what a caption expresses; cross-VLM consensus required. **No external proxy exists — §6 of the inventory calls the gap definitional** | none. Report as image-only; the human-coding study is its sole independent check |
| ID_09 | Environment | LEGC | weather/light features (fog, snow, overcast, backlight, wet surfaces) per unit | sonBASE noise 10 m + PolluMap NO₂ 20 m; **Basel measured Leq = the clean falsifier** |
| ID_10 | Beauty | VLM + transfer | caption sentiment + a scenicness model transferred from Scenic-Or-Not (GB) and calibrated on Salak et al. | Bevölkerungsbefragung Zürich (CC0, quarter, 1999–2025). **All national perception surveys are RED** — this indicator is the one most damaged by the circularity constraint |
| ID_11 | Fascination | EXT + LEGC | multi-extremity as "capacity to arrest attention" (hypothesis, stated as such) | Wikipedia pageviews per geolocated article; OSM viewpoints; own photo density = *recorded* attention (construct distance declared) |
| ID_12 | Mystery / discovery | LEGC + GRAD | occlusion and progressive-reveal features (path curving out of view, screening vegetation); GRAD marks where the visual field changes fast | VHM/swissSURFACE3D occlusion geometry; OSM path sinuosity |
| ID_13 | Readability / legibility | LEGC | landmark-presence and orientation-cue features per unit | swissNAMES3D named-object density/type/hierarchy (a ready-made Lynchian field) |
| ID_14 | Safety and comfort | LEGC | lighting, sightline, maintenance, shelter features | **Zürich per-luminaire (with orientation) + Sitzbankkataster** — the only physical measurement of this construct in the country |
| ID_15 | Appropriation / publicness | LEGC | furniture, thresholds, fences, private-signalling features | Zürich/GE/Lausanne furniture cadastres; ÖREB for *legal* publicness |
| ID_16 | Distinctiveness | **LOC (direct) + EXT** | `s15` localizability already measures "how identifiable is this place from its image" — that IS non-interchangeability; EXT adds which qualities make it so | computed swissNAMES3D type-profile distance to the national distribution. BLN/STL/ISOS = comparators to test against, never inputs |
| ID_17 | Authenticity | LEGC + repeat-view | local-vs-standardised construction features; **Smapshot 6-DoF repeat views share our frames' geometry** → direct persistence measurement | Zeitreise 1844→ structure survival; GWR build year |
| ID_18 | Cultural identity | LEGC + VLM | regional architectural-style features; caption-level cultural reference | swissNAMES3D toponym language; dialect atlases (SDS/SADS/AIS); commune language shares |
| ID_19 | Locally adapted solutions | **LEGC (the 44 features earn their keep)** | non-standardised construction features vs the national style distribution — a rarity computation over architectural features | cantonal building inventories BE/VD/ZH/AG; OSM roof:shape; GWR class |
| ID_20 | Heritage elements | LEGC | heritage-fabric features per unit | KGS A-objects, IVS historical routes, Wikidata, cantonal inventories |
| ID_21 | Place-referent continuity | repeat-view + proxy | Smapshot/LUBIS repeat-view change magnitude in embedding space | **GWR build year (already held)** + Zeitreise + GE per-building change history |
| ID_27 | Crossability / permeability | LEGC | path/opening/barrier features visible in frame | OSM footway/steps/sidewalk. **SchweizMobil + cantonal Wanderwege RED** (LABES ind35 source) |

## 2. Proxy-only — no defensible image route

Tested via `s27_indicator_proxies`: does LOCAL EMBEDDING STRUCTURE (SPEC profiles, AX, EXT, LOC,
GRAD) predict the proxy **above a geography-only baseline**, under the cell-mosaic spatial null
with n_eff-corrected inference and spatially-blocked CV? A null result is a registered finding.

| ID | indicator | proxy (resolution · coverage · access) | note |
|---|---|---|---|
| ID_22 | Familiarity | **STATPOP residence duration + prior residence** · hectare · national · open | **Closes a gap the design doc listed as TODO with no source.** Escalations: intervista Footprints (D), SHP |
| ID_23 | Social inclusivity | Swiss-SEP index on the 50 nearest households per building (C, restricted); open ladder: education → STATPOP composition → commune income | building-neighbourhood if the request succeeds |
| ID_24 | Activity / vitality | STATENT hectare employment + **opentransportdata realised arrivals/departures per stop×trip×day** + own photo density; ZH/BS counters for the fine test | |
| ID_25 | Mixed uses | **STATENT Simpson index over 794 NOGA activities** per hectare | zoning-derived use-mix is AMBER (LABES upstream) |
| ID_26 | Functional compatibility | ZH benches + green space + playgrounds + tree-shade geometry; OSM nationally | city-complete vs national-biased |
| ID_28 | Accessibility to services | **BFS Erreichbarkeit — road-network distance from every inhabited hectare to 35 service categories** | ready-made; ÖV-Güteklassen carries LABES overlap |
| ID_29 | Carrying capacity | **GWR `gstat` status codes** (projected/permitted/under construction/demolished) · **building** · national · daily | takes this from commune-level to ~10 m |
| ID_30 | Participative governance | **Gemeindeschreiberbefragung / Gemeindemonitoring** — census of all ~2,100 communes, 7 waves 1988–2023 + turnout 1960→ + Swissvotes; Basel per-polling-station for the fine test | the only credible non-LABES route |
| ID_31 | Institutional resource regime | **ÖREB per-parcel legal extract** + AV parcel fragmentation (20 cantons) | ownership itself blocked (Grundbuch = single-parcel enquiry only). Zoning-derived variables are the AMBER back door |

## 3. What this requires next

1. **Leg-C probe sets** for the FEATURE layer — the 44 retired terms plus the construct-specific
   features named above (sky fraction, occlusion, furniture, standardisation…). Human-curated per
   the registered policy.
2. **Acquisition** of the Group-A proxies (open download, ~150 entries) — CPU/network only.
3. **`s27_indicator_proxies`** built per `design_indicator_proxies.md`, with the pure-spatial-
   confound battery case as its real test.
4. **Per-indicator unit of analysis**, NOT one global unit: hectare where the proxy is hectare,
   building where GWR, city-only where the cadastre only exists there. The frontier table in the
   inventory §4 is the input to that decision.

## 4. Honest limits, stated up front

- **ID_08 atmosphere** has no external proxy at all; it is VLM-only, checked solely by the human
  study. Treated as the weakest link, and said so wherever it appears.
- **ID_10 beauty** loses every national perception survey to circularity; the Zürich survey is
  city-only and the transfer route is British. Report with wide uncertainty.
- **ID_03 topography and ID_06 scale** are honestly better measured from terrain/3-D data than
  from single frames; the image route is secondary and labelled as such.
- **ID_31 ownership** is unobtainable in bulk. Fragmentation is a substitute, not the construct.
