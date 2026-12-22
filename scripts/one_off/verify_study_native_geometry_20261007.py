"""Independent direct-geometry check of production numerical area/length enclosures."""
from pathlib import Path
import json,time
import numpy as np,pyarrow.parquet as pq,shapely
from assemble_study_population_20261007 import DEFAULT_OUT,digest,dump
from derive_environment_neighborhoods_20261007 import GeoPackage,TLM

def main():
    root=DEFAULT_OUT;directory=root/'neighborhood_geometry';files=sorted((directory/'r1024').glob('*.parquet'));gpkg=GeoPackage(TLM);checks=[];start=time.time()
    # Geographically spread completed computational tiles, plus the dense urban fixture.
    choices=[files[i] for i in np.linspace(0,len(files)-1,12,dtype=int)]
    urban=root.parent/'geometry_engineering/neighborhood_geometry/r1024/335_155.parquet'
    if urban.exists():choices.append(urban)
    for path in choices:
        base=pq.read_table(path,columns=['capture_id','capture_e','capture_n']);index=len(base)//2
        for radius in [512,1024,2048]:
            source=path.parent.parent/f'r{radius}'/path.name;table=pq.read_table(source).slice(index,1).to_pylist()[0];e,n=table['capture_e'],table['capture_n'];circle=shapely.Point(e,n).buffer(radius,quad_segs=4096)
            g,d=gpkg.query('tlm_bauten_gebaeude_footprint',circle,());g=g[shapely.is_valid(g)&~shapely.is_empty(g)]
            clipped=shapely.intersection(g,circle);truth={'building_union_area_m2':float(shapely.area(shapely.union_all(clipped))),'building_record_all_area_m2':float(shapely.area(clipped).sum())}
            g,d=gpkg.query('tlm_bb_bodenbedeckung',circle);valid=shapely.is_valid(g);g=g[valid];d=d.loc[valid]
            for name,kinds in [('forest',['Wald','Wald offen','Gebueschwald']),('water',['Stehende Gewaesser','Fliessgewaesser'])]:
                geom=shapely.union_all(g[d.objektart.isin(kinds).to_numpy()]);truth[name+'_area_m2']=float(shapely.area(shapely.intersection(geom,circle)))
                if name=='water':truth['water_original_boundary_m']=0. if shapely.is_empty(geom) else float(shapely.length(shapely.intersection(shapely.boundary(geom),circle)))
            for layer,prefix in [('tlm_strassen_strasse','road'),('tlm_oev_eisenbahn','rail')]:
                g,d=gpkg.query(layer,circle,['objektart','stufe','kunstbaute']);valid=shapely.is_valid(g);g=g[valid];d=d.loc[valid].reset_index(drop=True)
                for key,indices in d.groupby(['objektart','stufe','kunstbaute'],dropna=False).groups.items():
                    field=prefix+'__'+'__'.join(str(x) for x in key)+'__length_m';truth[field]=float(shapely.length(shapely.intersection(shapely.union_all(g[list(indices)]),circle)))
            for name,value in truth.items():
                lo=table.get(name+'_lower',0);hi=table.get(name+'_upper',0)
                # Polygon-circle approximation has <0.32 m² area error at max radius.
                tolerance=.5 if name.endswith('m2') else .01
                if not lo-tolerance<=value<=hi+tolerance:raise ValueError((path.name,radius,name,lo,value,hi))
                checks.append(dict(capture_id=table['capture_id'],radius=radius,field=name,lower=lo,direct=value,upper=hi))
            print(json.dumps(dict(tile=path.stem,radius=radius,checks=len(checks),seconds=time.time()-start)),flush=True)
    out=root/'geometry_diagnostics';out.mkdir(exist_ok=True);dump(out/'direct_geometry_validation.json',dict(checks=checks,passed=True,queries=len(choices)*3,scope='Independent native vector clipping on geographically spread completed tiles; an engineering validation sample, not candidate exclusion or study sites',implementation_sha256=digest(__file__),seconds=time.time()-start))
if __name__=='__main__':main()
