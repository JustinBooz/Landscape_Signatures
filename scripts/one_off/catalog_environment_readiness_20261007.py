#!/usr/bin/env python3
"""Current consumer registry; immutable source and first-tranche columns stay unchanged."""
import json
from pathlib import Path
import pyarrow.parquet as pq
import complete_environment_metadata_20261007 as s
from environment_measurements_20261007 import ROOT,PRIOR,OUT

def main():
    initial=json.loads((ROOT/'outputs/human_study_20261001/environmental_metadata_inventory_20261007/column_readiness.json').read_text());rows=[]
    aliases=json.loads((PRIOR/'image_adjustments/DONE.json').read_text())['metrics']['aliases']
    special={
      'labes_ind_neu14_staedtisches_gruen_pct':('excluded_invalid_mask',None,[],'Wrong land-class mask and point-sample estimator. Do not consume this field from the otherwise immutable first tranche.'),
      'canton':('replaced','v1/capture_context',['canton_2025'],'Containing dated polygon; no nearest-building transfer.'),
      'municipality_name':('replaced','v1/capture_context',['municipality_name_2025','municipality_bfs_2025','boundary_vintage'],'Containing dated polygon; survey uses separate 2020 keys.'),
      'nearest_gwr_distance_m':('replaced','v1/capture_context',['nearest_existing_gwr_distance_m','nearest_existing_gwr_EGID'],'2026 existing-building population, canonical capture coordinates.'),
      'labes_ind1_wald':('replaced','v1/capture_context',['forest_statistical_point_member','landuse_observation_year'],'Dated statistical-point membership; not visible percentage.'),
      'labes_ind17a_soemmerungsweiden':('replaced','v1/capture_context',['summer_pasture_statistical_point_member','landuse_observation_year'],'Dated statistical-point membership.'),
      'labes_ind2a_nutzungsvielfalt_lw':('replaced','completion_v1/capture_context_repairs',['agricultural_use_categories_67_scheme_2018','agricultural_2018_bfs'],'Original 2018 geometry and tax-municipality accounting.'),
      'labes_ind3_flaechenverbrauch_siedlung':('replaced','completion_v1/capture_rasters',['settlement_statistical_point','settlement_statistical_point_domain_valid'],'AS4=1; replaces empirical misclassified raster mask.'),
      'labes_ind7_versiegelung':('replaced','completion_v1/capture_rasters',['sealed_cover_statistical_point','sealed_cover_statistical_point_domain_valid'],'LC27 classes11,12,13; valid domain separate.'),
      'labes_ind15_naturueberlassene_flaeche':('replaced','completion_v1/capture_rasters',['alpine_fallow_statistical_point','alpine_fallow_statistical_point_domain_valid'],'Alpine component only, AS72 64/65/69/70/72; not all unmanaged landscape.'),
      'labes_ind8_bauen_ausserhalb_bauzone':('replaced','completion_v1/zoning_validity',['outside_zone_nearest_building_distance_m','outside_zone_distance_status','zoning_membership_uncertain'],'Outside-zone observation point to nearest building; invalid source-zone envelopes create uncertain membership. Rounded source search limited to5000m, missing cause not uniquely identified. Inside-valid-zone flag remains in capture_context_repairs.'),
      'labes_ind9_zerschneidung':('replaced','completion_v1/capture_context_repairs',['containing_nonbarrier_fragment_area_km2','fragment_membership_status'],'Barrier/ambiguous/unmatched states retained; not effective mesh size.'),
      'labes_ind32_anlagefrei':('replaced','completion_v1/capture_rasters',['installation_class_2020','installation_class_2020_source_valid'],'Zero is internally masked; valid categories1–4 are nominal.'),
      'labes_ind_neu12_landwirtschaftliche_intensitaet':('replaced','completion_v1/capture_rasters',['lwi_given_current_agriculture','lwi_conditional_valid','landuse_observation_year'],'2016–19 intensity with latest dated agriculture mask; new contextual derivative.'),
      'labes_ind14_licht':('replaced','completion_v1/capture_rasters',['night_radiance_2020','night_radiance_2020_source_valid'],'Canonical coordinate, actual raster CRS/masks.'),
      'labes_ind_neu2_abgeschiedenheit':('replaced','completion_v1/capture_rasters',['remoteness_minutes_2020','remoteness_minutes_2020_source_valid'],'Modeled travel minutes; canonical coordinate/masks.'),
      'labes_ind_neu14_ndvi_input_2020':('replaced','completion_v1/capture_rasters',['ndvi_2020','ndvi_2020_source_valid'],'Canonical coordinate, EPSG:21781 source,10m pixel,2020.'),
      'aspect_deg':('transformed','v1/image_adjustments',['aspect_deg','aspect_sin','aspect_cos','aspect_defined'],'Original metadata coordinate; finite angle and positive finite slope required.')}
    gwr={'nearest_building_year':'GBAUJ','nearest_building_floors':'GASTW','nearest_building_height_proxy_m':'GASTW','nearest_building_category':'GKAT','nearest_building_class':'GKLAS','nearest_building_dwellings':'GANZWHG','nearest_building_area_m2':'GAREA'}
    schemas={}
    for row in initial['existing_columns']:
        name=row['column'];status='retained_at_original_coordinates';dataset='v1/image_adjustments';fields=[aliases.get(name,name)];note=row['action']
        if row['status']=='exclude':status='excluded_from_predictors';dataset=None;fields=[]
        if name in gwr:
            status='replaced';dataset='v1/capture_context';fields=['nearest_existing_gwr_'+gwr[name],'nearest_existing_gwr_EGID','nearest_existing_gwr_distance_m'];note='Existing GWR points; dates/period validity retained. Nearest building is not a neighborhood aggregate.'
            if name=='nearest_building_height_proxy_m':note+=' Use storeys; 3×storeys remains only an optional arithmetic proxy, not measured height.'
        if row['role']=='Reconstruct survey context and uncertainty':
            status='replaced';dataset='completion_v1/survey';fields=['item','context_id','support','weighted_mean','n_valid','n_missing','effective_n','bootstrap_lower','bootstrap_upper','weighting_basis','fallback_used'];note='Join normalized item table through capture_context_repairs.survey_context_bfs_2020; no automatic fallback. Conditional bootstrap is not design-based municipality inference.'
        if name in special:status,dataset,fields,note=special[name]
        if dataset:
            directory=OUT.parent/dataset
            if dataset not in schemas:schemas[dataset]=pq.read_schema(next(directory.glob('part-*.parquet'))).names
            assert set(fields).issubset(schemas[dataset]),(name,fields,dataset)
        rows.append(dict(original_column=name,initial_status=row['status'],status=status,dataset=dataset,fields=fields,note=note))
    assert len(rows)==67 and len({r['original_column'] for r in rows})==67
    family_notes={
      0:('requires_candidate_definition','Location/radius input contract implemented; actual candidate frame and model release are not fixed.'),
      1:('built_awaits_release_input','Capture source/group/date/coordinate metadata prepared; bounded profile consumer distinguishes recorded versus usable support. Cell-fraction input must come from the release footprint evidence.'),
      2:('built_awaits_release_input','Bounded profile consumer binds visual/geographic arrays, axis IDs and uncertainty reference; no pre-release values.'),
      3:('built_awaits_release_input','Weighted local dispersion, explicit scale and radius, blocked CPU computation.'),
      4:('built_awaits_release_input','Exact distant nearest analogue, explicit reference/exclusion, blocked computation; no all-pairs matrix.'),
      5:('requires_population_definition','Consumer requires explicit weights; no scientific population weights invented.'),
      11:('built','Forest/NDVI nationally; mapped managed-green only in documented Zürich inventory support.'),
      14:('built','On-demand manifest-listed2mDEM tiles; full-footprint tile/valid coverage reported.'),
      17:('prepared','All35 service-distance fields joined at exact inhabited2021sourcehectare; no nearest-cell extrapolation. NativeCellSource query is reusable at supplied locations.'),
      18:('built_with_scope','Establishment/employment totals and sector share bounds implemented. No uniquely identified activity-mix entropy is inferred from disclosure-classed counts.'),
      21:('built','KGS representative points; national and regional/local IVS union lengths; TLM names; deduplicated Wikidata entities.'),
      22:('built_for_zurich','Tree records/species/status, union crowns, benches/playgrounds; other municipal inventories are optional extensions.'),
      23:('built_for_stl','ActualSTL polygon point/classes/areas; other reference schemes remain optional extensions.'),
      24:('prepared_for_labes','Weighted item/support estimates and2020historical context joins complete; Zürich local survey is a separate optional extension.')}
    families=[]
    for i,f in enumerate(initial['proposed_derivation_families']):
        status,note=family_notes.get(i,('built','Explicit-location/radius neighborhood engine; engineering queries verified.'))
        families.append(dict(family_id=i,proposed_columns=f['proposed_columns'],comparison=f['comparison'],status=status,note=note))
    s.dump(OUT/'column_readiness.json',dict(scope='Current consumer registry supersedes initial readiness classifications; original columns immutable',existing_columns=rows,proposed_families=families,unavailable_sources=initial['unavailable'],source_schemas=schemas))
    print(json.dumps(dict(existing_columns=len(rows),proposed_families=len(families))))
if __name__=='__main__':main()
