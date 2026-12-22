"""Consumer-facing field disposition for the verified national metadata generation."""
from pathlib import Path
import json
import pyarrow.parquet as pq
from assemble_study_population_20261007 import DEFAULT_OUT,BASE,ROOT,digest,dump

def main():
 root=DEFAULT_OUT;ready=root/'verified_bundle';accepted=json.loads((ready/'DONE.json').read_text());fields=json.loads((ready/'FIELDS.json').read_text());old=BASE/'completion_v1/column_readiness.json';initial=json.loads(old.read_text());rows=[]
 validation_receipts={}
 for relative in ['geometry_diagnostics/direct_geometry_validation.json','geometry_diagnostics/serial_repeat_validation.json','native_raster_validation.json','native_terrain_validation.json']:
  path=root/relative
  if json.loads(path.read_text()).get('passed') is not True:raise ValueError('Native validation not passed: '+relative)
  validation_receipts[relative]=digest(path)
 projection=root/'projection_engineering_r1024/DONE.json'
 if json.loads(projection.read_text())['rows']!=accepted['rows']:raise ValueError('Engineering projection is incomplete')
 contexts={}
 for name,directory,main_name,row_key in [('labes',BASE/'completion_v1/survey','part-00000.parquet','rows'),('zurich',root/'zh_survey_context_v2','response_distributions.parquet','response_distribution_rows')]:
  source_receipt=json.loads((directory/'DONE.json').read_text())
  if pq.ParquetFile(directory/main_name).metadata.num_rows!=source_receipt[row_key]:raise ValueError('Context survey row count changed: '+name)
  contexts[name]=dict(directory=str(directory),source_receipt_sha256=digest(directory/'DONE.json'),outputs=[dict(path=str(p),rows=pq.ParquetFile(p).metadata.num_rows,sha256=digest(p)) for p in sorted(directory.glob('*.parquet'))],scope='Separate dated/support-specific survey context; not individual study responses or automatic site-level outcomes')
 dump(root/'context_surveys.json',contexts)
 replacements={}
 for oldname,newname in [('road','road'),('rail','rail'),('station','station'),('river','river'),('lake','lake'),('forest','forest'),('building','building_footprint'),('settlement','settlement_centre')]:replacements['nearest_'+oldname+'_distance_m']=([newname+'__distance_m'],'Canonical coordinate; nearest mapped valid geometry, not route distance.')
 replacements.update({
 'nearest_water_distance_m':(['river__distance_m','lake__distance_m'],'Use minimum of the two finite distances; shared evidence, not a third independent measurement.'),
 'labes_ind4_verkehr_flaeche_laenge':(['road__distance_m','rail__distance_m'],'Use minimum road/rail distance for this legacy distance estimand; actual lengths are separate neighborhood fields.'),
 'nearest_road_class':(['road__source_label','road__nearest_geometry_tie_count'],'Mapped source category; missing label for tied nearest geometries.'),
 'landcover_class':(['landcover__source_label','landcover__distance_m','landcover__nearest_geometry_tie_count'],'Nearest class; distance zero identifies containment in valid mapped geometry, and ties remain ambiguous.'),
 'in_forest':(['forest__distance_m'],'Distance zero means containment in a valid mapped forest polygon; distance <=25m reproduces the legacy vicinity definition.'),
 'nearest_station_name':(['station__source_label','station__nearest_geometry_tie_count'],'Identifier for unique nearest geometry, not a numerical predictor.'),
 'nearest_settlement_name':(['settlement_centre__source_label','settlement_centre__nearest_geometry_tie_count'],'Identifier for unique nearest named point, not an urban edge.'),
 'elevation_m':(['canonical_elevation_m'],'Native2m DEM sample at the canonical coordinate; source coverage retained.'),
 'slope_deg':(['canonical_slope_central_difference_deg'],'Central finite difference on the native2m DEM; gaps remain missing.'),
 'aspect_deg':(['canonical_aspect_sin','canonical_aspect_cos'],'Downhill circular encoding; zero-gradient and missing-derivative aspects remain undefined.'),
 'labes_ind31a_gewaesserabschnitte_frei_begehbar':(['water_accessible_2020__distance_m','water_accessible_near_path_2020__distance_m'],'Legacy unfiltered field excluded. Replacement uses protocol accessibility codes and both stream and bank/shore layers; no accessible-route certification.'),
 'labes_ind35_erschliessung_fuss_wanderwege':(['path_density_source_cell_2020__value'],'Native1km support, numerically metres per square kilometre; not viewpoint connectivity.'),
 'labes_ind36_zersiedlung_wup':(['municipal_wup_2018__value'],'Native2018 polygon context; not a local urban quality measurement.'),
 'labes_ind_neu7_leitungen':(['overhead_powerline_2020__distance_m'],'Canonical Euclidean distance; no visibility or noise inference.'),
 'labes_ind_neu9_windanlagen':(['operational_wind_installation_2020__distance_m'],'Canonical Euclidean distance to source operational installations; no visibility/noise inference.')})
 for kind,prefix in [('road','road'),('building','building_footprint')]:
  for r in [100,250]:replacements[f'{kind}_density_{r}m']=([f'{prefix}__geometry_intersection_count_{r}m'],'Exact count of mapped valid geometries intersecting the circle; not area or length density.')
 for item in initial['existing_columns']:
  row=dict(item);name=row['original_column']
  if name in replacements:
   fs,note=replacements[name];row.update(status='prepared_at_canonical_coordinates',dataset='verified_bundle',fields=fs,note=note)
  elif row['dataset'] and row['dataset']!='completion_v1/survey' and all(c in fields for c in row['fields']):row.update(status='prepared_at_canonical_coordinates',dataset='verified_bundle')
  if row['dataset']=='verified_bundle':
   missing=set(row['fields'])-fields.keys()
   if missing:raise ValueError((name,missing))
  rows.append(row)
 notes={
 0:('prepared','All canonical capture records and coordinates retained; radius stack explicit; model release identity still pending.'),
 1:('prepared_capture_metadata_model_support_pending','Source/group/date/view counts are prepared per capture; usable mask/profile support requires the new release.'),
 2:('awaits_qualified_model','Frozen aligned visual/geographic profiles and uncertainty evidence unavailable to this metadata generation.'),
 3:('awaits_qualified_model','Profile-dispersion consumer certified on synthetic data; no new-model numerical values.'),
 4:('awaits_qualified_model','Distant analogue consumer certified; all-population runtime/metric and model inputs remain explicit.'),
 5:('requires_reference_weight_decision','Canonical candidate population adopted; reference weighting is a separate study choice.'),
 6:('prepared_with_numerical_bounds','Union cover and centroid record density are separate estimands, with bounds.'),
 7:('prepared_binned_estimates','Full-record grain quantile/IQR bins among centre-allocated footprints; exact clipping/refinement tool remains available.'),
 8:('prepared_with_numerical_bounds','Native13period record-area shares and unmatched/ambiguous/unknown shares.'),
 9:('requires_construction_cutoff','Executable interval-aware cutoff consumer built; no historical cutoff silently adopted.'),
 10:('prepared_with_numerical_bounds','Period entropy conditional on known-period record area, with continuity enclosure.'),
 11:('prepared_with_regional_scope','National mapped forest and native NDVI; managed green/crowns only within documented Zürich support.'),
 12:('prepared_native_statistical_points','Exact circle membership in dated100m land-use sampling points, not continuous visible-area fractions.'),
 13:('prepared_native_pixels','Native LWI means/sd conditional on the current dated agricultural domain; source support explicit.'),
 14:('prepared_native_moments_bounded_quantiles','Native2m elevation/slope moments;10m-bin quantile and relief enclosures; missing coverage retained.'),
 15:('prepared_with_numerical_bounds','Mapped water union cover and original-boundary lengths.'),
 16:('prepared_with_numerical_bounds','Source class/level/structure union lengths; exact same-level endpoint branching, not validated walkability.'),
 17:('prepared_native_source_context','All35service distances retain native2021inhabited-hectare support and missingness.'),
 18:('prepared_with_disclosure_bounds','Reported employment/establishment densities and sector-share intervals; no identified activity-mix entropy.'),
 19:('prepared_with_disclosure_bounds','Reported resident/household densities and residence/age/sex/household intervals; arbitrary within-hectare locations enclosed.'),
 20:('prepared_class_intervals','Education proportions bounded over ordinal share and population-size classes; imputation range retained.'),
 21:('prepared_mapped_inventories','KGS/Wikidata point counts/proximity, IVS lengths and TLM toponyms; not place attachment.'),
 22:('prepared_for_zurich','Regional tree/taxon/status, crown, managed-green, bench/playground measurements with coverage; Geneva optional extension unbuilt.'),
 23:('prepared_with_scope','16native reference point schemes; STL neighborhood mapped-class fractions; other schemes neighborhood shares unbuilt.'),
 24:('prepared_context_surveys','LABES weighted item summaries and Zürich year/support response distributions; no invented site-level outcomes.')}
 families=[dict(f, status=notes[f['family_id']][0],note=notes[f['family_id']][1]) for f in initial['proposed_families']]
 result=dict(scope='Authoritative consumer disposition for the verified national metadata bundle; supersedes prior registries for canonical-location use',population_rows=accepted['rows'],radii=accepted['radii'],bundle_receipt_sha256=digest(ready/'DONE.json'),existing_columns=rows,proposed_families=families,field_registry_path=str(ready/'FIELDS.json'),unavailable_sources=initial['unavailable_sources'],model_values_available=False,scientific_choices_pending=accepted['scientific_choices_pending'],implementation_sha256=digest(__file__),prior_registry_sha256=digest(old))
 dump(root/'column_readiness.json',result);dump(root/'READY.json',dict(metadata_bundle_verified=True,rows=accepted['rows'],radii=accepted['radii'],fields=accepted['fields'],model_values_available=False,real_sites_selected=False,registry_sha256=digest(root/'column_readiness.json'),bundle_receipt_sha256=digest(ready/'DONE.json'),native_validation_receipts=validation_receipts,engineering_projection_receipt_sha256=digest(projection),context_surveys_receipt_sha256=digest(root/'context_surveys.json')))
 print(json.dumps(dict(existing_columns=len(rows),proposed_families=len(families),fields=accepted['fields'])))
if __name__=='__main__':main()
