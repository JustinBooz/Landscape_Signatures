#!/usr/bin/env python3
"""Itemize audited columns and proposed derivations; never compute site predictors."""
from pathlib import Path
from collections import Counter
import json

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/human_study_20261001/environmental_metadata_inventory_20261007'
catalog=json.loads((OUT/'comparison_catalog.json').read_text())
existing={r['id']:r for r in catalog['measurements'][:67]}
groups=[]
def group(status,fields,role,action):
    groups.append(dict(status=status,fields=fields.split(),role=role,action=action))

group('usable','nearest_road_distance_m nearest_rail_distance_m nearest_station_distance_m nearest_river_distance_m nearest_lake_distance_m nearest_water_distance_m nearest_forest_distance_m nearest_building_distance_m nearest_settlement_distance_m',
      'Point proximity measurements',
      'Use as Euclidean distances to the stated mapped geometry/point. Water distance is the minimum of river/lake distances; do not count the three as independent evidence. Settlement distance is to a named point, not an urban edge.')
group('usable','nearest_road_class','Categorical physical context',
      'Use mapped road/path class as a category; it does not measure traffic volume or pedestrian quality.')
group('usable','elevation_m slope_deg','Point terrain',
      'Use observed values, preserving missingness (6.91% elevation, 7.65% slope). These are point/stencil measurements, not neighborhood relief or enclosure.')
group('usable','nearest_gwr_distance_m','Join-quality diagnostic',
      'Use to diagnose how far away the supplying registry point is. It is not a neighborhood building attribute; update it whenever the registry match is rebuilt.')
group('usable','nearest_station_name nearest_settlement_name','Labels only',
      'Use for identification and interpretation, not as numerical environmental predictors.')
group('usable','labes_ind14_licht','Coarse physical exposure',
      'Use the held 2020 night-radiance measurement at its 500 m support; not daytime brightness or current lighting.')
group('usable','labes_ind31a_gewaesserabschnitte_frei_begehbar','Point proximity measurement',
      'Use as distance to a water section classified as freely walkable. It does not certify a route or access at the recording position.')
group('usable','labes_ind35_erschliessung_fuss_wanderwege','Mapped contextual density',
      'Use source-polygon footpath/hiking-route density in m/km². It is not precise-viewpoint network connectivity.')
group('usable','labes_ind36_zersiedlung_wup labes_ind_neu14_staedtisches_gruen_pct','Municipal context only',
      'Use municipal WUP and municipal urban-green percentage at their own vintages. Repeated image rows do not create local variation or independent observations.')
group('usable','labes_ind_neu2_abgeschiedenheit','Modeled context',
      'Use source-modeled remoteness in minutes with its stated assumptions and 100 m raster support.')
group('usable','labes_ind_neu7_leitungen labes_ind_neu9_windanlagen','Point infrastructure proximity',
      'Use distances to mapped overhead lines and wind installations; neither measures visibility or sound exposure.')
group('usable','labes_ind_neu14_ndvi_input_2020','Raster vegetation index',
      'Use the 2020 NDVI value at the sampled location, preserving missingness. It is not canopy height or visible green; source cells are 10 m, with CRS EPSG:21781.')

group('adjust','road_density_100m road_density_250m','Rename; values can be retained',
      'Expose as road_segment_intersection_count_100m / _250m. They count geometries intersecting circles. True length density requires a separate derivation.')
group('adjust','building_density_100m building_density_250m','Rename; values can be retained',
      'Expose as building_footprint_intersection_count_100m / _250m. They are not built-area fractions. Keep the intersection/boundary counting convention explicit.')
group('adjust','landcover_class','Rename or replace, depending on the question',
      'Retain as nearest_tlm_landcover_class if nearest class is intended. For the class at a site, perform a containing-geometry/grid join with unmatched coverage recorded; do not treat nearest as containing.')
group('adjust','in_forest','Rename or recompute, depending on the question',
      'Retain as forest_within_25m. If actual containment is intended, derive point_in_forest from the polygon instead. No current values need changing merely to preserve the 25 m definition.')
group('adjust','nearest_building_year nearest_building_floors nearest_building_height_proxy_m nearest_building_category nearest_building_class nearest_building_dwellings nearest_building_area_m2',
      'Rebuild or qualify registry matches',
      'Retain matched EGID, status GSTAT, snapshot date and match distance; select the status population appropriate to the target date. For existing buildings use GSTAT=1004. Reject impossible/future construction years for that target. Preserve unknowns. Height remains 3 × floors and area remains ground area. These nearest-point attributes cannot replace neighborhood aggregates.')
group('adjust','canton municipality_name','Rebuild boundary join',
      'Join canonical candidate coordinates to dated authoritative polygons. Add municipality_bfs_id and boundary_vintage; the current names come from the nearest GWR point, possibly across a boundary.')
group('adjust','aspect_deg','Model-input transformation',
      'Keep the raw angle for description; derive aspect_sin and aspect_cos from radians for a regression/distance representation, plus aspect_defined. Preserve missing/undefined or unreliable flat-terrain orientations; specify that rule rather than treating north as missing or 359° as far from 1°.')
group('adjust','labes_ind1_wald labes_ind17a_soemmerungsweiden','Reconcile provenance and encoding',
      'Resolve the specification’s 2018 label against held source observation years 2013–2023. Record the point observation year. Values 0/100 encode membership at a 100 m statistical location; expose a binary class indicator or derive an explicit neighborhood share. They are not point-level percentages of visible forest/pasture.')
group('adjust','labes_ind2_veraenderung_lw_flaeche','Rename and restrict interpretation',
      'Expose as regional_agricultural_area_1000ha for the source period. It is a biogeoregion total, not a local change rate. Retain only as regional context if that is the intended comparison.')
group('adjust','labes_ind2a_nutzungsvielfalt_lw','Hold until source field is resolved',
      'Verify which source attribute implements the official category-count definition, then rejoin. DURCHSCHNI is currently selected; FREQUENCY is a candidate in the separate use-count layer, not an already certified replacement. Preserve tax-municipality attribution and source coverage.')
group('adjust','labes_ind3_flaechenverbrauch_siedlung labes_ind7_versiegelung labes_ind15_naturueberlassene_flaeche',
      'Validate class/domain masks',
      'Distinguish actual class absence from raster background/outside-domain zero. Validate the class lookup, especially the empirically selected settlement codes. Retain membership and valid-domain flags separately; area fractions require valid-area aggregation.')
group('adjust','labes_ind4_verkehr_flaeche_laenge','Rename; values can be retained',
      'Expose as nearest_transport_distance_m. The stored value is distance to road/rail geometry, not transport area or length.')
group('adjust','labes_ind8_bauen_ausserhalb_bauzone','Add domain/censoring information',
      'Expose as distance_to_buildings_outside_zone_m. Distinguish excluded zone interiors from unavailable source coverage; inspect the 5,000 m upper limit before treating it as an uncensored exact distance. Retain building and zoning dates separately.')
group('adjust','labes_ind9_zerschneidung','Relabel and resolve missingness',
      'Expose as containing_fragment_area_km2; distinguish barrier locations and unmatched polygons from missing data. It is not regional effective mesh size. Missingness is 40.09% of image rows.')
group('adjust','labes_ind32_anlagefrei','Resolve category coding',
      'Resolve observed code 0 against the declared 1–4 scheme. Preserve categorical encoding and coverage; do not assume equal numeric spacing or silently treat 0 as an infrastructure class.')
group('adjust','labes_ind_neu12_landwirtschaftliche_intensitaet','Preserve conditional domain',
      'Keep agricultural-domain membership, intensity-valid flag and mask/source vintages. Outside agriculture is not random missingness or intensity zero. Reconcile the agricultural class mask before using conditional averages.')
social=[k for k,r in existing.items() if r.get('spec',{}).get('category')=='perception']
group('adjust',' '.join(social),'Reconstruct survey context and uncertainty',
      'Recover municipality/biogeoregion provenance, fallback_used, item-specific respondent counts, weighting basis and uncertainty from the respondent data. Keep unweighted/weighted estimands distinct. Preserve item/category proportions rather than treating the two majority-category strings as scalar indices. Use as external contextual evaluation, not as site or participant outcomes.')

group('exclude','labes_ind11a_veraenderung_fliessgewaesser labes_ind11b_veraenderung_stehende_gewaesser',
      'National constants',
      'Keep as national context only. Constant values 21.5 and 0.6 cannot distinguish sites and add no predictor information beyond an intercept.')
group('exclude','labes_ind_neu12_lwi_raw_2019','Source/diagnostic only',
      'Keep to reproduce or diagnose the masked LWI measurement. Nonagricultural baseline values prevent interpreting it as agricultural intensity everywhere; it is not an independent second predictor.')

columns=[]
for g in groups:
    for f in g['fields']:
        assert f in existing,f
        columns.append(dict(column=f,status=g['status'],role=g['role'],action=g['action'],
                            comparison=existing[f]['comparison'],completeness=existing[f]['completeness']))
assert len(columns)==len(existing)==len({c['column'] for c in columns})
assert {c['column'] for c in columns}==set(existing)
counts=Counter(c['status'] for c in columns)

# Proposed names below describe work still to build, not columns found on disk.
derived=[]
def derive(priority,names,comparison,definition,source,dependency):
    derived.append(dict(priority=priority,proposed_columns=names.split(),comparison=comparison,
                        definition=definition,source=source,dependency=dependency))
derive('required preparation','candidate_id lv95_easting lv95_northing footprint_id radius_m model_release_id','C17',
       'One stable row per candidate recording location, canonical EPSG:2056 position, explicit spatial support and frozen model generation. Names may already exist upstream; their candidate-level assembly is new.',
       'Model capture/location records and candidate-frame definition','Candidate population and footprint definition; no radius chosen here.')
derive('required preparation','n_recorded_captures n_recorded_groups n_usable_views usable_cell_fraction source_share_<source> capture_year_min capture_year_max coord_basis coord_shift_m','C17',
       'Summarize actual observations supporting each candidate and their acquisition mixture. Counts describe recorded identities, not automatically independent visits. Keep unresolved dates/coordinates visible.',
       'views.parquet, captures_partition.parquet, group records and masks','Declared observation neighborhood and capture weighting.')
derive('required after release','visual_profile_<axis> geographic_profile_<axis> profile_uncertainty_ref','C16',
       'Assemble the release’s complete retained visual profile and its separate geographic prediction, bound to axis IDs and available uncertainty/support evidence. An uncertainty reference need not be a new estimated interval.',
       'New frozen corpus scores and place estimates','Qualified release. Do not invent a visual/geographic weighting or a joint posterior from marginal intervals.')
derive('required after release','local_visual_dispersion_<r>','C16',
       'Empirical dispersion of supported observed capture profiles around the candidate, with a declared visual metric, capture weights and support rule. Predicted geographic smoothness is not a substitute.',
       'New release profiles plus capture/group locations','Qualified release; radius, metric and dependence treatment must be specified.')
derive('required after release','distant_visual_analogue_distance_<r>_<D> analogue_reference_support','C16',
       'Distance from the candidate’s visual profile to a stated summary of geographically separated analogue profiles. D is the exclusion distance; reference support accompanies the estimate.',
       'New release and geographically indexed reference profiles','Qualified release; geographic exclusion, profile support, metric and analogue statistic must be specified. No corpus all-pairs matrix.')
derive('required preparation','reference_population_weight','C16',
       'Weight each reference/candidate unit according to the population the coverage criterion is intended to represent. Keep it separate from observation precision or feasibility.',
       'Explicit candidate/reference population definition','Population objective is not yet fixed; raw photograph counts are not an automatic national weight.')
derive('starting heuristic','building_footprint_fraction_<r> building_count_per_ha_<r>','C01',
       'Built fraction is union area of eligible footprints clipped to the analysis footprint divided by its declared area. Count density has its own explicit boundary convention. Incomplete mapped coverage is flagged, not interpreted as no buildings.',
       'TLM footprints and candidate geometry','Choose spatial support, geometric eligibility and coverage handling. These two quantities are not independent by default.')
derive('starting heuristic','footprint_area_median_<r> footprint_area_iqr_<r>','C02',
       'Distribution of building footprint sizes within the candidate neighborhood. Use full building size for grain and state which boundary buildings enter; clipped area belongs to cover, not necessarily grain.',
       'TLM footprints','Specify inclusion/weighting. No buildings means grain is undefined, not zero.')
derive('starting heuristic','building_period_area_share_<period>_<r> building_period_unknown_area_share_<r> building_gwr_unmatched_area_share_<r> building_gwr_ambiguous_area_share_<r>','C03',
       'Area-weighted construction-period composition, with unknown, unmatched and ambiguous support retained. Establish a building-level geometry/registry linkage before allocating area; choose one consistent area-weight basis.',
       'GWR GBAUP/GBAUJ/GSTAT/EGID/GEXPDAT and TLM footprints','Snapshot/status choice, spatial join and period intervals. Exact-year missingness must not erase known periods.')
derive('optional comparison','built_before_<t>_area_share_lower_<r> built_before_<t>_area_share_upper_<r>','C03',
       'If a period threshold t is adopted, bound the fraction definitely/possibly predating it. Intervals crossing t and unknown/unmatched area contribute to uncertainty, not invented exact years.',
       'Resolved period/area composition','Threshold is not chosen here; mid-century bins may straddle it.')
derive('optional comparison','construction_period_mix_entropy_<r>','C03',
       'Entropy of the stated construction-period shares, with unknown coverage reported separately. Interpretation is diversity of those bins, not continuous age variance.',
       'Resolved construction-period shares','Bins, weighting and handling of unknown periods; period widths differ.')
derive('optional comparison','forest_cover_fraction_<r> managed_green_fraction_<r> ndvi_mean_<r> ndvi_sd_<r> ndvi_valid_area_fraction_<r>','C04',
       'Spatial forest/managed-green proportions and area-supported NDVI summaries. Keep visible canopy, forest cover and spectral greenness distinct; managed-green inventories have regional coverage.',
       'TLM, NDVI raster and applicable municipal green polygons','Geometry/grid aggregation and source-date/domain checks. Average raster area, not imagery sampled unevenly along roads.')
derive('optional comparison','landuse_share_<class>_<r> landuse_mix_entropy_<r> agricultural_cover_fraction_<r> pasture_cover_fraction_<r> landuse_valid_area_fraction_<r> landuse_observation_year_min_<r> landuse_observation_year_max_<r>','C05',
       'Shares and diversity of a declared land-use classification over valid statistical cells/area, with measured coverage and observation-year spread. Not historical change or cadastral precision.',
       'Held Arealstatistik and validated LABES class rasters','Resolve class coding and source-vintage mismatch; declare lattice/area estimator and category scheme.')
derive('optional comparison','agricultural_lwi_mean_<r> agricultural_lwi_sd_<r> lwi_valid_agricultural_fraction_<r>','C05',
       'Summarize intensity only over agricultural land and report the fraction of that domain with valid intensity. Zero agricultural area makes the conditional statistic undefined.',
       'LWI raster plus validated agricultural mask','Mask/domain repair; do not impute the raw baseline into nonagricultural land.')
derive('optional; source reload needed','elevation_relief_p95_p05_<r> slope_mean_<r> slope_sd_<r> terrain_valid_area_fraction_<r>','C06',
       'Area-supported terrain relief and slope variation; point values repeated across images cannot establish these neighborhood quantities.',
       'DEM tiles, currently indexed but not cached','Retrieve/reload required tiles before derivation. No new acquisition is performed by this itemization.')
derive('optional comparison','water_area_fraction_<r> shoreline_length_density_<r>','C07',
       'Water area and shoreline length within the footprint, using explicit boundary and feature rules. Neither alone measures visible water or access.',
       'TLM standing water and river geometry','Declare whether line/polygon river representations and artificial banks are included; avoid duplicate edges.')
derive('optional comparison','road_length_density_<class>_<r> rail_length_density_<r> path_length_density_<r> intersection_density_<r>','C08',
       'Clipped network length per area and topological intersection counts. Separate road/path classes and grade-separated crossings; segment counts are not substitutes.',
       'TLM road/rail/path geometry and attributes; optionally OSM','Network topology, access/type coding and duplicate-feature checks.')
derive('optional comparison','access_<service>_road_distance_m access_reference_year access_cell_id access_match_distance_m access_status','C09',
       'Attach all relevant D_* service distances from one stated source year and actual inhabited hectare. Record missing/unrouteable/unmatched cases; any transfer from a nearby cell must be explicit.',
       'BFS accessibility; 35 existing raw D_* fields','Primarily a join, not a new routing calculation. Source road network excludes footpaths; uninhabited cells may have no value.')
derive('optional comparison','establishment_density_<r> employment_density_<r> employment_share_<sector>_<r> activity_mix_entropy_<r>','C09',
       'Contextual activity intensity and composition from the stated STATENT categories. Keep establishments, workers and FTE distinct.',
       'STATENT 2023 hectare table and NOLOC companion','Spatial aggregation; disclosure classes, unlocated counts, category denominator and vintage handling.')
derive('optional comparison','resident_density_<r> residence_duration_share_<bin>_<r> previous_residence_share_<category>_<r> age_share_<band>_<r> household_size_share_<bin>_<r>','C11',
       'Contextual population and household composition, including municipal residence-duration bins. Keep unknown/newborn categories and the relevant denominators; these do not describe individual study participants.',
       'STATPOP 2024 and NOLOC companion','Spatial aggregation and small-count disclosure handling. Do not silently substitute household totals for person totals.')
derive('optional comparison','education_share_<level>_<r> education_imputation_fraction_<r>','C11',
       'Educational composition among the source population aged 25–64, with imputation/classed-count evidence.',
       'BFS education 2023 hectare/USPAT/municipal tables','Select one spatial support and valid denominator. Does not supply an income/deprivation measure.')
derive('optional comparison','nearest_heritage_object_distance_m heritage_object_count_<r> historic_route_length_<r> toponym_count_<r> cultural_entity_count_<r>','C12',
       'Proximity/counts of inventoried heritage, IVS routes, names and knowledge-base entities, with source category/coverage separate. These measure documented recognition selectively.',
       'KGS, IVS, swissNAMES3D and Wikidata','Deduplicate entities/routes, retain inventory category and mapping coverage; absence is not placelessness.')
derive('optional; regional only','tree_density_<r> tree_species_mix_<r> recorded_crown_area_fraction_<r> bench_density_<r> playground_density_<r>','C04/C09',
       'Summaries of the mapped tree/amenity population in covered cities. Crown overlap must be unioned for area; species mix requires sufficiently identified trees.',
       'Applicable Zürich/Geneva inventories','Resolve overlapping inventories, status, geometry and municipal coverage. Cannot silently become a national predictor.')
derive('optional comparison','landscape_reference_class_<scheme> landscape_reference_share_<scheme>_<r> reference_coverage_<scheme>','C15',
       'Point assignment or neighborhood class composition from each actual mapped reference. Preserve overlaps, unmapped territory and the scheme/version.',
       'STL, agricultural/biogeographic and covered regional typologies','Join mapped products only. LKS policy prose is not a spatial classification; shared lineage remains explicit.')
derive('optional external evaluation','survey_<item>_context_mean survey_<item>_respondent_n survey_<item>_uncertainty survey_<item>_weighting_basis survey_<item>_context_id survey_<item>_fallback_used','C14',
       'Rebuild context-level survey estimates and their support, separately by item and survey scheme. Item proportions are needed where existing strings compress multiple answers.',
       'LABES respondent data; Zürich survey in its coverage','Weights/estimand and item missingness must be checked. These fields repair external context, not the human-study outcomes.')

result=dict(date='2026-10-07',scope='Column readiness itemization, not data derivation or an adopted predictor list',
            counts=dict(counts),existing_columns=columns,proposed_derivation_families=derived,
            unavailable=['National current canopy height/validated 3D enclosure','National modeled noise exposure','Study-time sound, weather and human responses','Participant familiarity/attachment','National parcel ownership/tenure and socioeconomic-position index'])
(OUT/'column_readiness.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')

def names(fs):return '<br>'.join('`'+x+'`' for x in fs)
def table(gs):
    lines=['| Exact existing columns | Role / adjustment | Use or required action |','|---|---|---|']
    for g in gs:lines.append(f"| {names(g['fields'])} | {g['role']} | {g['action']} |")
    return '\n'.join(lines)
md='''## Column readiness for the candidate-location table

**Follow-up itemization, 7 October 2026.** Every one of the 67 joined environmental columns is assigned exactly once: **24 usable within their stated meaning/support, 40 requiring an adjustment, and 3 unsuitable as site-selection predictors**. An adjustment can be a simple rename, a domain/quality flag, a circular-variable encoding, or a substantive rejoin/source repair. It does not mean all 40 values are wrong.

“Usable” means the existing measurement can be retained at its original location, date and scale, with missingness preserved. It does not mean every row is valid or that the column belongs in the final 18-site regression. All columns still need a verified image/capture/candidate link. Repaired or newly chosen coordinates require resampling/rejoining; neighborhood questions require aggregation rather than copying a point or municipal value. The three name labels/quality fields in the usable group have explicitly limited roles below.

### Usable existing measurements

'''+table([g for g in groups if g['status']=='usable'])+'''

### Existing measurements needing adjustment

'''+table([g for g in groups if g['status']=='adjust'])+'''

### Retain outside the site-predictor set

'''+table([g for g in groups if g['status']=='exclude'])+'''

### Columns still to derive or join

The exact proposed names, definitions, source data and dependencies are itemized in [FUTURE_WORK: candidate columns](FUTURE_WORK.md#candidate-columns-to-derive-or-join-2026-10-07). These are proposed column families, not columns already on disk and not a requirement to fit all of them. `<r>`, `<D>`, `<t>`, `<axis>` and category placeholders remain unspecified choices.

The structural requirements are candidate identities/support, new-release profiles, empirical local visual dispersion, geographically separated visual-analogue distance and reference-population weights. Built coverage, grain and construction-period composition implement the starting heuristic. Vegetation, agriculture, terrain, water, networks, services, population, heritage and reference-class summaries are additional families for selected comparisons. Most can be assembled from held data; neighborhood terrain requires source tiles to be reloaded. Full definitions distinguish joins from genuinely new calculations.

National canopy height/validated enclosure and national noise exposure are not certified ready sources in this inventory. Study-time sound/weather and participant familiarity/attachment require new observations. They should not be listed as columns that can simply be computed from the existing metadata.

Machine-readable itemization: [column_readiness.json](../outputs/human_study_20261001/environmental_metadata_inventory_20261007/column_readiness.json).
'''
(OUT/'column_readiness.md').write_text(md)

future='''### Candidate columns to derive or join (2026-10-07)

Requested itemization, not an adopted predictor set or an implemented schema. `<r>` denotes a declared neighborhood support; `<D>` a geographic exclusion; `<t>` a construction-date threshold; category/axis placeholders expand only after their scheme is chosen. None is fixed here. “Starting heuristic” refers to the previously discussed building descriptors; optional families are needed only for comparisons retained in the eventual design. Audit of already-held columns: [column readiness](environmental_metadata_inventory_20261007.md#column-readiness-for-the-candidate-location-table).

Every derived variable needs a source version/date, spatial support, unit, valid-domain/coverage information, missingness reason and derivation version. Not-applicable, unobserved, masked, unlocated and true zero are different states. Source imputation/disclosure classes and observation dates remain attached. These companions are required provenance, not automatically extra regressors. No variable list increases the effective site sample size beyond the 18 selected locations.

| Priority / comparison | Proposed output columns | Definition / calculation | Source / prerequisite |
|---|---|---|---|
'''
for d in derived:
    future+=f"| {d['priority']}; {d['comparison']} | {names(d['proposed_columns'])} | {d['definition']} | {d['source']}. {d['dependency']} |\n"
future+='''
**Separate acquisition/validation gaps:** candidate-ready national canopy height, visible enclosure/sky view, modeled noise, air pollution, current traffic/pedestrian activity, property ownership/tenure and socioeconomic-position data are not established by the audited holdings. The 3D-building reader needs repair/validation; municipal tree and sound inventories have regional coverage. Additional sources or field observations would be needed if those comparisons are adopted. Participant history/familiarity, study-time audio/weather and attachment/attention responses are study observations, not pre-existing selection covariates.
'''
p=ROOT/'v2/FUTURE_WORK.md';text=p.read_text()
start='<!-- environmental-column-derivations:start -->';end='<!-- environmental-column-derivations:end -->'
block=start+'\n'+future+'\n'+end+'\n\n'
if start in text:
    a=text.index(start);b=text.index(end,a)+len(end);text=text[:a]+block.rstrip()+text[b:]
else:
    anchor='## 2026-10-05: distributed optimization of a single Biel fit'
    assert anchor in text;text=text.replace(anchor,block+anchor,1)
p.write_text(text)
print(json.dumps(dict(existing_counts=dict(counts),derived_families=len(derived))))
