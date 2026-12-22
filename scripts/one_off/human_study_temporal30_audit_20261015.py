#!/usr/bin/env python3
"""Independent final identity, camera and register checks; no national scan."""
import json,re,hashlib,copy
from pathlib import Path
import numpy as np
import pandas as pd
from pyproj import Transformer,Geod
ROOT=Path('/home/jubooz/landscape_signatures');OUT=ROOT/'outputs/human_study_20261001/temporal30_20261015';DATA=Path('/media/jubooz/EXTERNAL_2/human_study_temporal30_20261015');OLD=Path('/media/jubooz/EXTERNAL_2/human_study_option_c_expansion_20261015')
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 r=read(OUT/'RANKING.json');by={x['pair_id']:x for x in r['records']};rev=read(OUT/'REVIEW_CHECKPOINT.json');records=[];tr=Transformer.from_crs(4326,2056,always_xy=True);geo=Geod(ellps='WGS84');build=pd.read_parquet(OLD/'verified_residential_buildings.parquet');xy=build[['GKODE','GKODN']].to_numpy();year=build.GBAUJ.to_numpy();prior=read(OUT/'BRIEF.json')['prior_pair_ids'];redirects=[]
 for v in rev['records']:
  p=copy.deepcopy(by[v['candidate']]);assert p['pair_id'] not in prior
  emb=v['embed_url'];pid=re.search(r'!1s([^!]+)!2m2',emb)[1];lat=float(re.search(r'!1d([^!]+)',emb)[1]);lon=float(re.search(r'!2d([^!]+)',emb)[1]);e,n=tr.transform(lon,lat)
  p['retrieval_pair_id']=p['pair_id'];p['ui_before_pano_id']=pid
  if pid!=p['before_pano_id']:
   redirects.append(dict(candidate=p['pair_id'],requested=p['before_pano_id'],displayed=pid,reason='Google UI resolved a different panorama; use actual displayed identity and camera coordinates.'))
   p['pair_id']=hashlib.sha256('|'.join([pid,p['after_pano_id'],p['after_build_id']]).encode()).hexdigest()[:20]
  p.update(before_pano_id=pid,before_lat=lat,before_lon=lon,before_e=e,before_n=n,before_date=v['date'],before_year=int(v['date'][:4]))
  d=float(np.hypot(e-p['after_e'],n-p['after_n']));geod=geo.inv(lon,lat,p['after_lon'],p['after_lat'])[2];assert d<=10 and geod<=10,(v['candidate'],d)
  p['separation_m']=d;p['geodesic_separation_m']=geod
  media=read(DATA/'review'/f"{v['candidate']}.json")['after'];assert media['ready'] and not media['nearby_substitution'];assert str(media['pano_id'])==str(p['after_pano_id']);assert str(media['build_id'])==str(p['after_build_id']);assert media['date'][:10]==p['after_date'][:10];assert sha(Path(media['image']))==media['image_sha256']
  da=np.hypot(xy[:,0]-e,xy[:,1]-n);db=np.hypot(xy[:,0]-p['after_e'],xy[:,1]-p['after_n']);interval=(year>int(v['date'][:4]))&(year<int(p['after_date'][:4]));metrics={}
  for radius in [100,250,500]:
   z=build[(da<=radius)&(db<=radius)&interval]
   metrics[str(radius)]={'buildings':len(z),'registered_ground_area_m2':float(z.GAREA.sum()),'registered_dwellings':float(z.GANZWHG.fillna(0).sum()),'years':sorted(set(z.GBAUJ.astype(int))),'egids':z.EGID.astype(int).tolist()}
   if pid==by[v['candidate']]['before_pano_id']:
    prior_metric=dict(p['metrics'][str(radius)]);prior_metric['egids']=sorted(prior_metric['egids']);check=dict(metrics[str(radius)]);check['egids']=sorted(check['egids']);assert check==prior_metric,(v['candidate'],radius,check,prior_metric)
  assert metrics['100']['buildings']>=2
  p.update(metrics=metrics,review=v,media=media);records.append(p)
 overlaps=[]
 for i,a in enumerate(records):
  for b in records[:i]:
   x=set(a['metrics']['100']['egids']);y=set(b['metrics']['100']['egids']);j=len(x&y)/max(1,len(x|y));dist=float(np.hypot(a['after_e']-b['after_e'],a['after_n']-b['after_n']))
   if j>.2 or dist<200:overlaps.append(dict(a=a['retrieval_pair_id'],b=b['retrieval_pair_id'],jaccard=j,camera_distance_m=dist))
 out=dict(complete=True,records=records,count=len(records),redirects=redirects,nearby_or_overlapping_candidates=overlaps,checks={'unique_pairs':len({r['pair_id'] for r in records}),'nominal_max_separation_m':max(r['separation_m'] for r in records),'independent_register_recalculation':True,'exact_apple_id_build_date_and_sha256':True,'google_displayed_id_date_and_embed_coordinates':True},bindings={str(p):sha(p) for p in [OUT/'RANKING.json',OUT/'REVIEW_CHECKPOINT.json',OLD/'verified_residential_buildings.parquet']})
 (OUT/'FINAL_AUDIT.json').write_text(json.dumps(out,ensure_ascii=False,indent=2));print(json.dumps({k:v for k,v in out.items() if k not in ['records','bindings']},ensure_ascii=False,indent=2))
if __name__=='__main__':main()
