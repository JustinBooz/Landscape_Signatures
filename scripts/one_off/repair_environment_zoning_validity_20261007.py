#!/usr/bin/env python3
"""Conservative unknown-zone mask for invalid source geometries, beside immutable joins."""
import hashlib,json,time
from pathlib import Path
import numpy as np,pyarrow as pa,pyarrow.parquet as pq,shapely
import complete_environment_metadata_20261007 as s
from environment_measurements_20261007 import OUT,ROOT

def repaired_distance(distance,status,inside_valid_zone,invalid_envelope_count):
    distance=np.asarray(distance,dtype=float).copy();status=np.asarray(status,dtype=object).copy()
    uncertain=(~np.asarray(inside_valid_zone,dtype=bool))&(np.asarray(invalid_envelope_count)>0)
    distance[uncertain]=np.nan;status[uncertain]='uncertain_invalid_zone_geometry'
    return distance,status,uncertain

def main():
    stage=OUT/'zoning_validity';stage.mkdir(exist_ok=True)
    source=ROOT/'geodata/LABES/labes_31a_gewaesserabschnitte_frei_begehbar/LABES_31a_GIS/LABES_31a_Gewaesserabschnitte_frei_begehbar_shapes/bauzone_2017_und_2007.shp'
    binding=dict(source=[s.identity(source.with_suffix(e)) for e in ['.shp','.shx','.dbf','.prj']],upstream=s.identity(OUT/'capture_context_repairs/DONE.json'),code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    path=stage/'INPUTS.json'
    if path.exists():assert json.loads(path.read_text())==binding
    else:s.dump(path,binding)
    if (stage/'DONE.json').exists():return
    d=s.vector(source,columns=['FID_ch_are']);d=d[d.FID_ch_are>=0];bad=d.geometry.to_numpy()[~shapely.is_valid(d.geometry.to_numpy())]
    bounds=shapely.bounds(bad);assert np.isfinite(bounds).all(),'Cannot spatially bound invalid zones; withhold zone-exterior classification'
    tree=shapely.STRtree(shapely.envelope(bad));rows=0;uncertain_count=0
    for p in sorted((OUT/'capture_context_repairs').glob('part-*.parquet')):
        s.guard();t=pq.read_table(p,columns=['capture_id','capture_e','capture_n','inside_2017_building_zone','outside_zone_nearest_building_distance_m','outside_zone_distance_status'])
        points=shapely.points(t['capture_e'].to_numpy(),t['capture_n'].to_numpy());pairs=tree.query(points,predicate='intersects');count=np.bincount(pairs[0],minlength=len(t))
        distance,status,uncertain=repaired_distance(t['outside_zone_nearest_building_distance_m'].to_numpy(),t['outside_zone_distance_status'].to_numpy(),t['inside_2017_building_zone'].to_numpy(),count)
        out=pa.table(dict(capture_id=t['capture_id'],invalid_2017_zone_envelope_match_count=count,zoning_membership_uncertain=uncertain,outside_zone_nearest_building_distance_m=pa.array(distance,from_pandas=True),outside_zone_distance_status=status))
        target=stage/p.name;temp=target.with_suffix('.tmp');pq.write_table(out,temp,compression='zstd');temp.replace(target);rows+=len(t);uncertain_count+=int(uncertain.sum())
    s.dump(stage/'DONE.json',dict(rows=rows,invalid_zone_geometries=len(bad),uncertain_capture_rows=uncertain_count,outputs=[s.identity(p) for p in sorted(stage.glob('part-*.parquet'))],completed_at=time.strftime('%Y-%m-%dT%H:%M:%S%z'),rule='Inside a valid zone remains excluded; any otherwise-outside point in an invalid-zone envelope has unknown zoning and no outside-zone distance. Envelopes are conservative, not repaired polygons.'))
    print(json.dumps(dict(stage='zoning_validity',rows=rows,uncertain_capture_rows=uncertain_count)),flush=True)
if __name__=='__main__':main()
