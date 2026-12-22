#!/usr/bin/env python3
"""Metadata-only closer-view sensitivity; original photographic panel remains frozen."""
import hashlib,json,sqlite3,itertools
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'graph_pipeline/outputs_v2_7b/landscape_content_separation_20260923/full_capture_crossings_20260924'
OUT=BASE/'viewpoint_sensitivity'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def shortlist(rows):return sorted(rows,key=lambda x:(x[0],x[1],x[2]))[:8]
def choose(p,q,xy):
 valid=[]
 for a,b in itertools.product(p,q):
  ids=[a[3],a[4],b[3],b[4]]
  if len(set(ids))!=4:continue
  sep=np.linalg.norm(xy[[a[3],a[4]]]-xy[[b[3],b[4]]],axis=1)
  if min(sep)<250:continue
  valid.append((a[0]+b[0],a[1]+b[1],a[2],b[2],a,b,float(min(sep))))
 return min(valid,key=lambda x:x[:4]) if valid else None

def main():
 assert shortlist([(2,0,1,0,1),(1,4,2,0,1)])[0][0]==1
 xy=np.array([[0.,0.],[1.,0.],[300.,0.],[301.,0.]])
 a=(1.,0.,1,0,1);b=(1.,0.,2,2,3)
 assert choose([a],[b],xy)[-1]==300
 assert choose([a],[a],xy) is None
 assert choose([a],[b],xy/2) is None
 source=BASE/'primary_unique/pairs.sqlite';up=json.loads((BASE/'primary_unique/complete.json').read_text());assert sha(source)==up['database_sha256']
 OUT.mkdir(exist_ok=True)
 identity={str(p):sha(p) for p in [Path(__file__),ROOT/'v2/acquisition_viewpoint_sensitivity_20260924.md',BASE/'photographic_overlap/rectangles.parquet',BASE/'observations.parquet']};identity['pair_database']=up['database_sha256']
 d=pd.read_parquet(BASE/'observations.parquet',columns=['global_index','sequence_id','lv95_easting','lv95_northing','heading_normalized_deg']);n=len(d)
 seq,names=pd.factorize(d.sequence_id,sort=True);ns=len(names);xy=d[['lv95_easting','lv95_northing']].to_numpy();hd=d.heading_normalized_deg.to_numpy();gi=d.global_index.to_numpy();lookup=pd.Series(np.arange(n),index=gi)
 rectangles=pd.read_parquet(BASE/'photographic_overlap/rectangles.parquet');targets={};info={}
 for r in rectangles.itertuples():
  ids=lookup.loc[[r.global_index_c_p,r.global_index_d_p,r.global_index_c_q,r.global_index_d_q]].to_numpy();code=int(r.sequence_c*ns+r.sequence_d)
  targets[code]=[xy[ids[:2]].mean(0),xy[ids[2:]].mean(0)];info[code]=(int(r.rectangle_id),ids)
 keep={k:[[],[]] for k in targets};counts={k:[0,0] for k in targets};codes=np.array(list(targets),dtype=np.int64)
 db=sqlite3.connect(f'file:{source}?mode=ro',uri=True);cur=db.execute('SELECT pair_key FROM pairs ORDER BY pair_key');processed=0
 while True:
  rows=cur.fetchmany(100000)
  if not rows:break
  keys=np.array(rows,dtype=np.int64).ravel();i=keys//n;j=keys%n;c=np.minimum(seq[i],seq[j])*ns+np.maximum(seq[i],seq[j]);ok=np.isin(c,codes);keys,i,j,c=keys[ok],i[ok],j[ok],c[ok]
  for code in np.unique(c):
   z=c==code;aa=i[z];bb=j[z];kk=keys[z];flip=seq[aa]>seq[bb];a=np.where(flip,bb,aa);b=np.where(flip,aa,bb);mid=(xy[a]+xy[b])/2;dist=np.linalg.norm(xy[a]-xy[b],axis=1);angle=abs((hd[a]-hd[b]+180)%360-180)
   for place in range(2):
    near=np.flatnonzero(np.linalg.norm(mid-targets[code][place],axis=1)<=50)
    counts[code][place]+=len(near)
    rows2=[(float(dist[t]),float(angle[t]),int(kk[t]),int(a[t]),int(b[t])) for t in near]
    keep[code][place]=shortlist(keep[code][place]+shortlist(rows2))
  processed+=len(rows)
  if processed%5000000==0:print(f'{processed}/{up["unique_primary_candidate_pairs"]}',flush=True)
 assert processed==up['unique_primary_candidate_pairs'];db.close();out=[]
 for code in sorted(targets):
  rid,ids=info[code];best=choose(*keep[code],xy)
  r={'rectangle_id':rid,'candidates_p':counts[code][0],'candidates_q':counts[code][1],'alternative_found':best is not None,'original_distance_p_m':float(np.linalg.norm(xy[ids[0]]-xy[ids[1]])),'original_distance_q_m':float(np.linalg.norm(xy[ids[2]]-xy[ids[3]]))}
  if best:
   a,b=best[4:6];r.update(pc=int(gi[a[3]]),pd=int(gi[a[4]]),qc=int(gi[b[3]]),qd=int(gi[b[4]]),distance_p_m=a[0],distance_q_m=b[0],minimum_separation_m=best[-1])
  out.append(r)
 result=pd.DataFrame(out);result.to_parquet(OUT/'alternatives.parquet',index=False)
 complete={'complete':True,'identity':identity,'checks':4,'rectangles':len(out),'alternatives_found':int(result.alternative_found.sum()),'original_median_pair_distance_m':float(np.median(result[['original_distance_p_m','original_distance_q_m']])),'alternative_median_pair_distance_m':float(np.nanmedian(result[['distance_p_m','distance_q_m']])),'output_sha256':sha(OUT/'alternatives.parquet'),'scope':'metadata sensitivity only, not verified overlap or semantic evidence'}
 (OUT/'complete.tmp.json').write_text(json.dumps(complete,indent=2)+'\n');(OUT/'complete.tmp.json').replace(OUT/'complete.json');print(json.dumps(complete),flush=True)
if __name__=='__main__':main()
