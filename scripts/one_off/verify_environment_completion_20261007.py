#!/usr/bin/env python3
"""Stream final sidecar invariants and verify saved engineering queries."""
import hashlib,json,time
from pathlib import Path
from collections import Counter
import numpy as np,pyarrow.parquet as pq
import complete_environment_metadata_20261007 as s
from environment_measurements_20261007 import PRIOR,OUT

def verify_outputs(directory):
    d=json.loads((directory/'DONE.json').read_text());rows=0
    for item in d['outputs']:
        assert s.identity(item['path'])==item,('Changed output',item['path']);rows+=pq.ParquetFile(item['path']).metadata.num_rows
    assert rows==d['rows'];return rows

def main():
    counts={};valid=Counter();fragment=Counter();distance=Counter();survey_join=Counter();n=0
    for stage in ['survey','capture_rasters','capture_context_repairs','zoning_validity']:counts[stage]=verify_outputs(OUT/stage)
    for source in sorted((PRIOR/'capture_context').glob('part-*.parquet')):
        t=pq.read_table(source,columns=['capture_id','capture_e','capture_n']);r=pq.read_table(OUT/'capture_rasters'/source.name);c=pq.read_table(OUT/'capture_context_repairs'/source.name)
        for other in [r,c]:
            for key in ['capture_id','capture_e','capture_n']:assert t[key].equals(other[key]),(source.name,key)
        n+=len(t)
        for col in r.column_names:
            if col.endswith('_source_valid'):valid[col]+=sum(r[col].to_pylist())
        a=r['installation_class_2020'].to_numpy();assert np.isin(a[np.isfinite(a)],[1,2,3,4]).all()
        a=r['ndvi_2020'].to_numpy();assert ((a[np.isfinite(a)]>=-1)&(a[np.isfinite(a)]<=1)).all()
        lwi=r['lwi_given_current_agriculture'].to_numpy();ag=r['agriculture_statistical_point'].to_numpy();assert np.all(ag[np.isfinite(lwi)]==True)
        z=pq.read_table(OUT/'zoning_validity'/source.name);assert z['capture_id'].equals(t['capture_id'])
        outside=z['outside_zone_nearest_building_distance_m'].to_numpy();inside=c['inside_2017_building_zone'].to_numpy();uncertain=z['zoning_membership_uncertain'].to_numpy();assert np.isnan(outside[inside|uncertain]).all()
        status=c['fragment_membership_status'].to_numpy();area=c['containing_nonbarrier_fragment_area_km2'].to_numpy();assert np.isnan(area[status!='NO']).all();assert (area[np.isfinite(area)]>=0).all()
        keys=c['survey_context_bfs_2020'].to_numpy();jan=c['municipality_2020_jan_bfs'].to_numpy();october=c['municipality_2020_oct_bfs'].to_numpy();ok=np.isfinite(keys);assert (keys[ok]==jan[ok]).all() and (keys[ok]==october[ok]).all();assert not any(c['survey_fallback_used'].to_pylist())
        fragment.update(status);distance.update(z['outside_zone_distance_status'].to_pylist());survey_join.update(dict(stable_context=int(ok.sum()),with_respondents=int((c['survey_context_respondents'].to_numpy()>0).sum())))
    assert n==counts['capture_rasters']==counts['capture_context_repairs']==9945391
    nb=OUT/'neighborhood_benchmark/measurements';counts['neighborhood_queries']=verify_outputs(nb);assert counts['neighborhood_queries']==72
    diagnostics=Counter();radii=Counter()
    for path in sorted(nb.glob('part-*.parquet')):
        row=pq.read_table(path).to_pylist()[0];radii[row['radius_m']]+=1
        for col in ['building_footprint_fraction','forest_cover_fraction','water_cover_fraction']:
            assert -1e-10<=row[col]<=1+1e-10,(path,col,row[col])
        if row['footprint_record_clipped_area_m2']:
            assert abs(sum(v for k,v in row.items() if k.startswith('period_record_area_share_'))-1)<1e-10
        else:assert row['footprint_area_median_m2'] is None
        for col in ['population_BBTOT','activity_B08EMPT']:
            v=json.loads(row[col]);assert v['location_and_disclosure_lower']<=v['location_and_disclosure_upper'];assert v['disclosure_uniform_cell_lower']<=v['observed_uniform_cell_estimate']<=v['disclosure_uniform_cell_upper']+1e-8
        education=json.loads(row['education_2023'])
        for key,v in education.items():
            if key.endswith('_lower') and v is not None:assert 0<=v<=education[key.replace('_lower','_upper')]<=1
        terrain=json.loads(row['terrain']);assert 0<=terrain['tile_coverage_fraction']<=1+1e-10
        diagnostics.update(dict(with_buildings=int(row['footprint_record_count']>0),with_landuse=int(row['landuse_valid_statistical_points']>0),with_dem=int(terrain['valid_pixels']>0),with_ndvi=int(json.loads(row['ndvi_2020'])['valid_pixels']>0)))
    supplements=OUT/'supplement_benchmark/measurements';counts['supplement_queries']=verify_outputs(supplements);assert counts['supplement_queries']==78
    region=Counter()
    for path in sorted(supplements.glob('part-*.parquet')):
        row=pq.read_table(path).to_pylist()[0]
        for key in ['zh_trees','zh_crowns','zh_green','zh_benches','zh_playgrounds']:
            v=json.loads(row[key]);assert 0<=v['coverage_fraction']<=1+1e-10
            if v['coverage_fraction']==0:assert v['status']=='outside_documented_regional_support' and 'record_count' not in v
            if key=='zh_trees':region.update([v['status']])
    result=dict(verified_at=time.strftime('%Y-%m-%dT%H:%M:%S%z'),rows=counts,capture_valid_raster_counts=dict(valid),fragment_status_counts=dict(fragment),outside_zone_distance_status_counts=dict(distance),survey_join_counts=dict(survey_join),benchmark_radii=dict(radii),benchmark_coverage=dict(diagnostics),regional_coverage_states=dict(region),gpu_used=False,verification_code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    s.dump(OUT/'verification.json',result);print(json.dumps(result,indent=2))
if __name__=='__main__':main()
