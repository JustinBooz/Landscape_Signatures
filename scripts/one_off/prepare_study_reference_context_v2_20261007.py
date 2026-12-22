"""Native landscape reference classes at all canonical points; ambiguity remains explicit."""
from pathlib import Path
import argparse,concurrent.futures,json,time
import numpy as np,pyarrow as pa,pyarrow.parquet as pq,shapely
import environment_measurements_20261007 as em
import pyogrio
from assemble_study_population_20261007 import DEFAULT_OUT,ROOT,digest,dump,binding,guard

def specs():
 base=ROOT/'geodata/reference_typologies';result=[]
 def add(name,archive,member,columns,layer=None):result.append(dict(name=name,archive=str(base/archive),path='/vsizip/'+str(base/archive)+'/'+member,columns=columns,layer=layer))
 add('biogeographic_2020','biogeographic_regions_opal/biogeographische_regionen_2056.shp.zip','N2020_Revision_BiogeoRegion.shp',['RegionNumm','RegionName','Unterregio','Unterreg_1','Version'])
 add('uzl_main','biogeographic_regions_opal/uzl-hauptregionen.zip','UZL_HReg.shp',['HRCode','HRName'])
 add('uzl_subregion','biogeographic_regions_opal/uzl-subregionen.zip','UZL_SReg.shp',['HRCode','SRCode','SRName','SRICode'])
 add('agroscope_landscape','agroscope_agri_landscape_types/Geodat_Agrarlandschaftstypen_201001.zip','AgrLTyp.shp',['Landschaft'])
 for name,column in [('sied_gep','LT_Siedl'),('feucht','LT_FGeb'),('AlpineLS','Berglandsc'),('Syn_Nutz','NutzSyn'),('Topogr','Topogr'),('Geologie','Geologie'),('Grossl','Grosslands'),('Syn_Nat','LT_Natur'),('Orograph','Orograph'),('Klima','Klima')]:add('agroscope_'+name,'agroscope_agri_landscape_types/Geodat_Grundlagenanalyse_201001.zip',name+'.shp',[column])
 add('bern_landscape_concept','cantonal_landscape_concepts/BE/klek.gpkg.zip','KLEK.gpkg',['landtyp','landtypt_bez_de','landtypt_bez_fr'],'geodb.klek_landtypk_vw')
 p=ROOT/'geodata/STL/landschaftstypologie_extracted/Shape/Landschaftstypologie_Schweiz.shp';result.append(dict(name='stl',archive=None,path=str(p),columns=['TYP_NR','STAND'],layer=None))
 return result

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,default=DEFAULT_OUT);args=ap.parse_args();root=args.out;out=root/'reference_context_v2';out.mkdir(parents=True,exist_ok=True);files=sorted((root/'captures').glob('part*.parquet'));plan=specs()
 for spec in plan:
  directory=out/spec['name'];directory.mkdir(exist_ok=True);paths=[Path(spec['archive'])] if spec['archive'] else list(Path(spec['path']).parent.glob(Path(spec['path']).stem+'.*'));contract=dict(spec=spec,inputs=binding(paths),capture_receipt_sha256=digest(root/'captures/DONE.json'),implementation_sha256=digest(__file__))
  if (directory/'INPUTS.json').exists() and json.loads((directory/'INPUTS.json').read_text())!=contract:raise ValueError('Changed inputs')
  dump(directory/'INPUTS.json',contract)
  if (directory/'DONE.json').exists():continue
  guard(out);start=time.time();frame=pyogrio.read_dataframe(spec['path'],layer=spec['layer'],columns=spec['columns']).to_crs(2056);geoms=frame.geometry.to_numpy();ok=shapely.is_valid(geoms)&~shapely.is_empty(geoms);bad=shapely.STRtree(shapely.envelope(geoms[~ok])) if (~ok).any() else None;d=frame.loc[ok].reset_index(drop=True);tree=em.prepared_tree(geoms[ok]);counts={}
  def run(path):
   target=directory/path.name
   if target.exists() and target.with_suffix('.json').exists():return json.loads(target.with_suffix('.json').read_text())
   t=pq.read_table(path,columns=['capture_id','capture_e','capture_n']);points=shapely.points(t['capture_e'].to_numpy(),t['capture_n'].to_numpy());index,count=em.membership(tree,points);uncertain=np.zeros(len(t),bool)
   if bad is not None:
    pairs=bad.query(points,predicate='intersects');uncertain[np.unique(pairs[0])]=True
   valid=(count==1)&~uncertain;values={'match_count':count,'invalid_source_envelope_overlap':uncertain}
   for column in spec['columns']:
    source=d[column].astype('string').to_numpy(na_value=None);a=np.full(len(t),None,object);a[valid]=source[index[valid]];values[column]=pa.array(a,type=pa.string())
   temp=target.with_suffix('.tmp');pq.write_table(pa.table(dict(capture_id=t['capture_id'],**{spec['name']+'__'+k:v for k,v in values.items()})),temp,compression='zstd');temp.replace(target);r=dict(rows=len(t),unique_valid=int(valid.sum()),unmatched=int((count==0).sum()),ambiguous=int((count>1).sum()),invalid_envelope=int(uncertain.sum()),sha256=digest(target));dump(target.with_suffix('.json'),r);return r
  with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
   for r in pool.map(run,files):
    for k in ['rows','unique_valid','unmatched','ambiguous','invalid_envelope']:counts[k]=counts.get(k,0)+r[k]
  dump(directory/'DONE.json',dict(**counts,source_features=len(frame),invalid_geometries=int((~ok).sum()),seconds=time.time()-start,inputs_sha256=digest(directory/'INPUTS.json')));print(json.dumps(dict(scheme=spec['name'],**counts,seconds=time.time()-start)),flush=True)
 dump(out/'DONE.json',dict(schemes=[s['name'] for s in plan],complete_population=True,scope='Point membership in native reference polygons; category codes kept as strings. These are reference classifications, not validated visual model labels or place-attachment outcomes.',unavailable='Held van Strien/Gret-Regamey DCEC archive contains source code only, no classified map to join.'))
if __name__=='__main__':main()
