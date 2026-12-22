#!/usr/bin/env python3
"""Held cultural/reference and Zurich-inventory measurements at explicit locations/radii."""
import argparse,hashlib,json,re,zipfile,xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np,pandas as pd,pyarrow as pa,pyarrow.parquet as pq,shapely
import environment_measurements_20261007 as em
import complete_environment_metadata_20261007 as storage
import pyogrio

PROXY=Path('/media/jubooz/DISK_2/proxy_data');NS='{http://www.interlis.ch/INTERLIS2.3}'

def xtf_records(path,kind):
    records=[];geoms=[];seen=set()
    with zipfile.ZipFile(path) as z:
        member=next(n for n in z.namelist() if n.endswith('.xtf'))
        with z.open(member) as source:
            for event,obj in ET.iterparse(source,events=['end']):
                tag=obj.tag.rsplit('}',1)[-1]
                if 'TID' not in obj.attrib:continue
                selected=tag.endswith('.KGS_Objekt') if kind=='kgs' else tag.endswith('.ivs_linienobjekte_lv95')
                if selected:
                    key=obj.attrib['TID']
                    if key in seen:raise ValueError('Duplicate source object ID')
                    seen.add(key)
                    coords=[(float(c.findtext(NS+'C1')),float(c.findtext(NS+'C2'))) for c in obj.iter(NS+'COORD')]
                    if any(True for _ in obj.iter(NS+'ARC')):raise ValueError('Curved IVS geometry needs an explicit curve reader')
                    if kind=='kgs':
                        if len(coords)!=1:raise ValueError('One KGS representative point required')
                        g=shapely.Point(coords[0]);category=obj.findtext(NS+'KGS_Kategorie')
                    else:
                        if len(coords)<2:raise ValueError('Invalid IVS polyline')
                        g=shapely.LineString(coords);category=obj.find(NS+'Role_ivs_signatur_linie').attrib['REF']
                    records.append(dict(source_id=key,category=category));geoms.append(g)
                obj.clear()
    return np.asarray(geoms,dtype=object),pd.DataFrame(records)

class Layer:
    def __init__(self,geoms,attributes,mode,coverage=None):
        self.invalid=int((~shapely.is_valid(geoms)).sum());ok=shapely.is_valid(geoms)&~shapely.is_empty(geoms)
        self.g=np.asarray(geoms,dtype=object)[ok];self.d=attributes.loc[ok].reset_index(drop=True);self.tree=shapely.STRtree(self.g);self.mode=mode;self.coverage=coverage
    def query(self,polygon,centre):
        region=polygon if self.coverage is None else shapely.intersection(polygon,self.coverage);fraction=region.area/polygon.area
        if region.is_empty:return dict(status='outside_documented_regional_support',coverage_fraction=0.)
        ids=self.tree.query(region,predicate='intersects');g=self.g[ids];d=self.d.iloc[ids]
        out=dict(status='mapped_records_only',coverage_fraction=fraction,record_count=len(ids),invalid_source_records_excluded=self.invalid)
        if self.mode=='points':
            out['record_count_per_ha_covered']=len(ids)/(region.area/10000)
            out['record_counts_by_category']={str(k):int(v) for k,v in d.category.fillna('unknown').value_counts().items()}
            if 'status' in d:out['record_counts_by_source_status']={str(k):int(v) for k,v in d.status.fillna('unknown').value_counts().items()}
            if len(self.g) and self.coverage is None:
                nearest=int(self.tree.nearest(centre));out['nearest_representative_point_m']=float(shapely.distance(centre,self.g[nearest]));out['nearest_source_id']=str(self.d.source_id.iloc[nearest])
        else:
            clipped=shapely.intersection(g,region);union=shapely.union_all(clipped)
            if self.mode=='lines':
                out['union_length_m']=float(union.length);out['union_length_m_per_ha_covered']=float(union.length/(region.area/10000))
                out['union_length_m_by_category']={str(c):float(shapely.union_all(clipped[d.category.eq(c).to_numpy()]).length) for c in d.category.dropna().unique()}
            else:
                out['union_area_fraction_of_covered']=float(union.area/region.area)
                out['class_area_fractions_of_covered']={str(c):float(shapely.union_all(clipped[d.category.eq(c).to_numpy()]).area/region.area) for c in d.category.dropna().unique()}
                out['record_area_overlap_m2']=float(shapely.area(clipped).sum()-union.area)
                hits=self.tree.query(centre,predicate='intersects');out['centre_classes']=sorted(set(str(c) for c in self.d.iloc[hits].category.dropna()))
        return out

def read_layer(path,idcol,category,mode,coverage=None,layer=None,statuscol=None):
    columns=list(dict.fromkeys(c for c in [idcol,category,statuscol] if c is not None))
    d=pyogrio.read_dataframe(path,layer=layer,columns=columns).to_crs(2056)
    # Repeated IDs are allowed only when geometry and category also agree.
    d['_wkb']=shapely.to_wkb(d.geometry);d=d.drop_duplicates(columns+['_wkb']).reset_index(drop=True)
    attrs=pd.DataFrame(dict(source_id=d[idcol],category=d[category] if category else 'mapped_record'))
    if statuscol:attrs['status']=d[statuscol]
    return Layer(d.geometry.to_numpy(),attrs,mode,coverage)

def sources():
    return {
      'kgs':next((PROXY/'kgs_inventar').glob('*.xtf.zip')),
      'ivs_national':next((PROXY/'ivs_nat').glob('*.xtf.zip')),
      'ivs_regional_local':next((PROXY/'ivs_reg_loc').glob('*.xtf.zip')),
      'stl':em.ROOT/'geodata/STL/landschaftstypologie_extracted/Shape/Landschaftstypologie_Schweiz.shp',
      'zh_trees':PROXY/'zh_baumkataster/baumkataster_baumstandorte.geojson',
      'zh_crowns':PROXY/'zh_baumkataster/baumkataster_kronendurchmesser.geojson',
      'zh_green':PROXY/'zh_gruenflaechen/gruenflaechen.geojson',
      'zh_benches':PROXY/'zh_sitzbankkataster/bankstandorte_ogd.geojson',
      'zh_playgrounds':PROXY/'zh_spielplaetze/poi_spielplatz_view.geojson',
      'wikidata':PROXY/'wikidata_ch_geo_entities/wikidata_ch_geo_entities__entities.json',
      'boundaries_2020':em.OUT/'sources/boundaries_2020-10.gpkg'}

def wikidata_records(raw):
    rows=[];invalid=0
    for r in raw['bindings']:
        value=r.get('coord',{}).get('value','')
        point=shapely.from_wkt(value,on_invalid='ignore')
        if point is None or point.is_empty or point.geom_type!='Point' or not np.isfinite([point.x,point.y]).all() or abs(point.x)>180 or abs(point.y)>90:
            invalid+=1;continue
        rows.append((r['item']['value'],point.x,point.y))
    d=pd.DataFrame(rows,columns=['source_id','lon','lat']).drop_duplicates();counts=d.groupby('source_id').size();ambiguous=set(counts[counts>1].index);d=d[~d.source_id.isin(ambiguous)].reset_index(drop=True)
    return d,invalid,len(ambiguous)

def prepare(paths):
    result={}
    for name in ['kgs','ivs_national','ivs_regional_local']:
        g,d=xtf_records(paths[name],'kgs' if name=='kgs' else 'ivs');result[name]=Layer(g,d,'points' if name=='kgs' else 'lines')
    result['stl']=read_layer(paths['stl'],'ROW_ID','TYP_NR','polygons')
    boundary=pyogrio.read_dataframe(paths['boundaries_2020'],layer='tlm_hoheitsgebiet',where="icc = 'CH' AND objektart = 'Gemeindegebiet' AND bfs_nummer = 261",columns=['bfs_nummer']).to_crs(2056)
    assert len(boundary)>0;coverage=shapely.union_all(boundary.geometry.to_numpy())
    for name,idcol,category,mode in [('zh_trees','id','baumnamelat','points'),('zh_crowns','id',None,'polygons'),('zh_green','id','produkt','polygons'),('zh_benches','id','sitzbankmodelle','points'),('zh_playgrounds','id','typ','points')]:
        result[name]=read_layer(paths[name],idcol,category,mode,coverage,statuscol='status' if name=='zh_trees' else None)
    d,invalid,ambiguous=wikidata_records(json.loads(paths['wikidata'].read_text()))
    e,n=em.pyproj.Transformer.from_crs(4326,2056,always_xy=True).transform(d.lon,d.lat)
    result['wikidata']=Layer(shapely.points(e,n),pd.DataFrame(dict(source_id=d.source_id,category='geolocated entity')),'points')
    result['wikidata'].ambiguous_entities_excluded=ambiguous;result['wikidata'].invalid_coordinate_records_excluded=invalid
    return result

def main():
    p=argparse.ArgumentParser();p.add_argument('--locations',type=Path,required=True);p.add_argument('--radii',type=float,nargs='+',required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    assert all(np.isfinite(r) and r>0 for r in a.radii);a.out.mkdir(parents=True,exist_ok=True);paths=sources()
    inputs=dict(locations=storage.identity(a.locations),radii=a.radii,sources={k:storage.identity(v) for k,v in paths.items()},stl_sidecars=[storage.identity(paths['stl'].with_suffix(ext)) for ext in ['.dbf','.shx','.prj']],code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    bind=a.out/'INPUTS.json'
    if bind.exists():assert json.loads(bind.read_text())==inputs
    else:storage.dump(bind,inputs)
    storage.guard();layers=prepare(paths);storage.dump(a.out/'source_summary.json',{k:dict(records=len(v.g),invalid=v.invalid,ambiguous_entities_excluded=getattr(v,'ambiguous_entities_excluded',0),invalid_coordinate_records_excluded=getattr(v,'invalid_coordinate_records_excluded',0)) for k,v in layers.items()})
    locations=pq.read_table(a.locations).to_pandas();assert not locations.location_id.duplicated().any();rows=[];ordinal=0
    for loc in locations.itertuples():
        for radius in a.radii:
            target=a.out/f'part-{ordinal:06d}.parquet';ordinal+=1
            if target.exists():continue
            storage.guard();centre=shapely.Point(loc.easting,loc.northing);poly=centre.buffer(radius,quad_segs=64)
            row=dict(location_id=loc.location_id,radius_m=radius,easting=loc.easting,northing=loc.northing)
            for name,layer in layers.items():row[name]=json.dumps(layer.query(poly,centre),sort_keys=True,allow_nan=False)
            temp=target.with_suffix('.tmp');pq.write_table(pa.Table.from_pylist([row]),temp,compression='zstd');temp.replace(target)
            if ordinal%12==0:print(json.dumps(dict(completed=ordinal)),flush=True)
    storage.dump(a.out/'DONE.json',dict(rows=ordinal,outputs=[storage.identity(f) for f in sorted(a.out.glob('part-*.parquet'))],scope='Mapped inventory records; regional inventories are not national absence tests, heritage is not placelessness, and reference classes are not outcomes'))
if __name__=='__main__':main()
