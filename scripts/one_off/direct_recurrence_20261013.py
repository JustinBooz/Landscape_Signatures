#!/usr/bin/env python3
"""Exact, resumable, bounded-query/full-reference direct recurrence evaluation."""
from __future__ import annotations
import argparse, hashlib, json, os, time
from pathlib import Path
import numpy as np
import pandas as pd
import shapely
from shapely.geometry import shape
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits
from visual_recurrence_photo_evidence_20261013 import recover

ROOT=Path(__file__).resolve().parents[2]
DISK=Path('/media/jubooz/DISK_4')
PLAN=DISK/'multilevel_axis_display_50m_20261011/observed/PLAN.json'
FIT=DISK/'plonk_localizability_20261012'
OUT=DISK/'direct_recurrence_20261013'
RADII=np.array([1000.,5000.,20000.,50000.,100000.])
VARIANTS=['all','different_family','verified_reference','fit_track','half0','half1','quarter0']
FAMILY=np.array([0,1,1,2,3,4,1,1])
COLS=['capture_id','capture_e','capture_n','source_code','group_id','independent_support_eligible','capture_track','season','year','n_supported_views']

def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def read(p):return json.loads(Path(p).read_text())
def clean(x):
 if isinstance(x,dict):return {str(k):clean(v) for k,v in x.items()}
 if isinstance(x,(tuple,list)):return [clean(v) for v in x]
 if isinstance(x,np.ndarray):return clean(x.tolist())
 if isinstance(x,np.generic):return clean(x.item())
 if isinstance(x,float) and not np.isfinite(x):return None
 if isinstance(x,Path):return str(x)
 return x
def write(p,x):
 p=Path(p);q=p.with_suffix(p.suffix+'.tmp');q.write_text(json.dumps(clean(x),indent=2,allow_nan=False)+'\n');q.replace(p)
def hashed(a):
 a=np.asarray(a,dtype=np.uint64).copy()
 with np.errstate(over='ignore'):
  a+=np.uint64(0x9e3779b97f4a7c15);a=(a^(a>>30))*np.uint64(0xbf58476d1ce4e5b9);a=(a^(a>>27))*np.uint64(0x94d049bb133111eb);a^=a>>31
 return a
def log(event,**x):print(json.dumps(clean(dict(event=event,time=time.strftime('%Y-%m-%dT%H:%M:%S%z'),**x))),flush=True)
def polygon():
 j=read(FIT/'swiss_support.geojson')
 return shape(j) if j['type'] not in ('Feature','FeatureCollection') else shape(j['geometry']) if j['type']=='Feature' else shapely.union_all([shape(f['geometry']) for f in j['features']])

def pair_distances(qx,x):
 q=np.asarray(qx,np.float64);x=np.asarray(x,np.float64)
 return np.maximum(np.sum(q*q,axis=1)[:,None]+np.sum(x*x,axis=1)[None,:]-2*q@x.T,0)

def best_block(qx,qmeta,x,meta,radii=RADII):
 """Exact native distances; every geographic/source exclusion precedes minimization."""
 d2=pair_distances(qx,x)
 qxy=qmeta[['capture_e','capture_n']].to_numpy(np.float64);xy=meta[['capture_e','capture_n']].to_numpy(np.float64)
 geo2=(qxy[:,None,0]-xy[None,:,0])**2+(qxy[:,None,1]-xy[None,:,1])**2
 qid=qmeta.capture_id.to_numpy();rid=meta.capture_id.to_numpy()
 qg=qmeta.group_id.to_numpy();rg=meta.group_id.to_numpy()
 base=(qid[:,None]!=rid[None,:]) & ~((qg[:,None]>=0)&(rg[None,:]>=0)&(qg[:,None]==rg[None,:]))
 # Unknown groups hash by distinct capture identity, flagged separately; this
 # does not convert those records into verified independent acquisitions.
 keys=np.where(rg>=0,rg, -(rid+1));hv=hashed(keys.astype(np.uint64))
 variants=[np.ones((1,len(meta)),bool),FAMILY[qmeta.source_code.to_numpy()][:,None]!=FAMILY[meta.source_code.to_numpy()][None,:],meta.independent_support_eligible.to_numpy()[None,:],(meta.capture_track.to_numpy()==0)[None,:],((hv&1)==0)[None,:],((hv&1)==1)[None,:],((hv&3)==0)[None,:]]
 dist=np.full((len(qx),len(variants),len(radii)),np.inf);ids=np.full(dist.shape,-1,np.int64);counts=np.zeros(dist.shape,np.int64)
 for vi,v in enumerate(variants):
  eligible=base&v
  for ri,r in enumerate(radii):
   ok=eligible&(geo2>=r*r);counts[:,vi,ri]=ok.sum(axis=1)
   vals=np.where(ok,d2,np.inf);ii=np.argmin(vals,axis=1);vv=vals[np.arange(len(qx)),ii]
   dist[:,vi,ri]=vv;ids[:,vi,ri]=np.where(np.isfinite(vv),rid[ii],-1)
 return dist,ids,counts

def prepare(out):
 out.mkdir(parents=True,exist_ok=True);plan=read(PLAN);b=plan['binding']
 identity=dict(plan_sha256=sha(PLAN),model=b['model'],axes=b['axes'],radii_m=RADII.tolist(),variants=VARIANTS,seed=20261013,random_queries=256,producer_sha256=sha(__file__),registration_sha256=sha(ROOT/'v2/direct_recurrence_registration_20261013.md'))
 if (out/'INPUTS.json').exists():
  if read(out/'INPUTS.json')!=identity:raise ValueError('Different generation; do not resume')
  return plan
 poly=polygon();cm=pd.read_parquet(FIT/'confirmation.parquet');gm=pd.read_parquet(FIT/'gallery.parquet')
 def inside(m):return shapely.intersects_xy(poly,m.capture_e.to_numpy(),m.capture_n.to_numpy())
 eligible=cm.loc[inside(cm)].copy();selected=eligible.iloc[np.argsort(hashed(eligible.capture_id.to_numpy()^np.int64(20261013)))[:256]]
 gallery=gm.loc[inside(gm)];ids=np.array(sorted(set(selected.capture_id)|set(gallery.capture_id)),np.int64)
 meta,x,_=recover(plan,ids)
 extra=pd.read_parquet(b['metadata'],columns=COLS,filters=[('capture_id','in',ids.tolist())]).set_index('capture_id').loc[ids].reset_index()
 if not np.array_equal(extra[['capture_e','capture_n']].to_numpy(),meta[['capture_e','capture_n']].to_numpy()):raise ValueError('Metadata binding mismatch')
 extra['query_random']=extra.capture_id.isin(selected.capture_id);extra['query_gallery']=extra.capture_id.isin(gallery.capture_id)
 extra['profile_norm']=np.linalg.norm(x.astype(np.float64),axis=1)
 extra.to_parquet(out/'queries.parquet',index=False);np.save(out/'queries.npy',x)
 write(out/'QUERY.json',dict(schema='direct-recurrence-query-panel-v1',queries=extra.to_dict('records'),random_panel_size=len(selected),gallery_size=len(gallery),selection='256 lowest seeded capture-ID hashes in Swiss confirmation cohort plus the existing Swiss gallery; distances not inspected'))
 identity['query_meta_sha256']=sha(out/'queries.parquet');identity['query_profiles_sha256']=sha(out/'queries.npy')
 # Keep fixed-input identity independent of output artifact hashes on resume.
 write(out/'QUERY_BINDING.json',identity);write(out/'INPUTS.json',{k:v for k,v in identity.items() if not k.startswith('query_')})
 log('prepared',queries=len(ids),random=len(selected),gallery=len(gallery));return plan

def scan(out,threads=12,block=8192,max_shards=None):
 plan=prepare(out);b=plan['binding'];qm=pd.read_parquet(out/'queries.parquet');qx=np.load(out/'queries.npy').astype(np.float64)
 qb=read(out/'QUERY_BINDING.json')
 if sha(out/'queries.parquet')!=qb['query_meta_sha256'] or sha(out/'queries.npy')!=qb['query_profiles_sha256']:raise ValueError('Query cache changed')
 stat=Path(b['metadata']).stat()
 if stat.st_size!=b['metadata_identity']['bytes'] or stat.st_mtime_ns!=b['metadata_identity']['mtime_ns']:raise ValueError('Metadata changed')
 m=pd.read_parquet(b['metadata'],columns=COLS).set_index('capture_id',drop=False);poly=polygon();parts=out/'parts';parts.mkdir(exist_ok=True)
 start=time.monotonic()
 for si,s in enumerate(b['shards'][:max_shards]):
  op=parts/f'{si:03d}.npz';rp=parts/f'{si:03d}.json'
  if rp.exists():
   receipt=read(rp)
   if receipt['inputs_sha256']!=sha(out/'INPUTS.json') or sha(op)!=receipt['output_sha256']:raise ValueError('Part binding changed')
   continue
  t=time.monotonic()
  for key,ik in [('mean','mean_identity'),('shard','shard_identity')]:
   st=Path(s[key]).stat()
   if st.st_size!=s[ik]['bytes'] or st.st_mtime_ns!=s[ik]['mtime_ns']:raise ValueError('Source changed')
  if sha(s['shard'])!=s['shard_sha256'] or sha(s['mean'])!=s['mean_sha256']:raise ValueError('Source hash changed')
  with np.load(s['shard']) as z:ids=z['capture_id']
  if np.any(np.diff(ids)<=0):raise ValueError('Unsorted IDs')
  meta=m.loc[ids];inside=shapely.intersects_xy(poly,meta.capture_e.to_numpy(),meta.capture_n.to_numpy())
  x=np.load(s['mean'],mmap_mode='r');assert x.shape==(len(ids),2112)
  dist=np.full((len(qx),len(VARIANTS),len(RADII)),np.inf);best=np.full(dist.shape,-1,np.int64);counts=np.zeros(dist.shape,np.int64)
  for offset in range(0,len(ids),block):
   ix=np.arange(offset,min(len(ids),offset+block));ix=ix[inside[ix]]
   if not len(ix):continue
   xx=np.asarray(x[ix],np.float64)
   if not np.isfinite(xx).all():raise ValueError('Nonfinite native profile')
   dd,ii,nn=best_block(qx,qm,xx,meta.iloc[ix]);counts+=nn
   better=(dd<dist)|((dd==dist)&(ii>=0)&((best<0)|(ii<best)));dist[better]=dd[better];best[better]=ii[better]
  tmp=op.with_suffix('.tmp')
  with tmp.open('wb') as f:np.savez_compressed(f,distance_squared=dist,candidate_id=best,eligible_count=counts)
  tmp.replace(op);write(rp,dict(inputs_sha256=sha(out/'INPUTS.json'),shard=si,rows=len(ids),inside=int(inside.sum()),seconds=time.monotonic()-t,output_sha256=sha(op),source_mean_sha256=s['mean_sha256']))
  log('shard_done',shard=si+1,total=len(b['shards']),seconds=time.monotonic()-t,elapsed_s=time.monotonic()-start)
 if max_shards is None:reduce(out,plan,qm,qx,m)

def reduce(out,plan=None,qm=None,qx=None,m=None):
 plan=read(PLAN) if plan is None else plan;b=plan['binding'];qm=pd.read_parquet(out/'queries.parquet') if qm is None else qm;qx=np.load(out/'queries.npy').astype(np.float64) if qx is None else qx
 m=pd.read_parquet(b['metadata'],columns=COLS).set_index('capture_id',drop=False) if m is None else m
 dist=np.full((len(qx),len(VARIANTS),len(RADII)),np.inf);ids=np.full(dist.shape,-1,np.int64);counts=np.zeros(dist.shape,np.int64);total=inside=0;seconds=0
 for si in range(len(b['shards'])):
  rp=out/'parts'/f'{si:03d}.json';op=rp.with_suffix('.npz');r=read(rp)
  if r['inputs_sha256']!=sha(out/'INPUTS.json') or sha(op)!=r['output_sha256']:raise ValueError('Incomplete or changed part')
  with np.load(op) as z:
   dd=z['distance_squared'];ii=z['candidate_id'];counts+=z['eligible_count']
   better=(dd<dist)|((dd==dist)&(ii>=0)&((ids<0)|(ii<ids)));dist[better]=dd[better];ids[better]=ii[better]
  total+=r['rows'];inside+=r['inside'];seconds+=r['seconds']
 assert total==b['observed_captures']
 if np.any(np.diff(dist,axis=2)<-1e-12):raise ValueError('Geographic exclusion curve not monotone')
 selected=np.unique(ids[ids>=0]);sm,sx,_=recover(plan,selected);sx=sx.astype(np.float64);index={int(v):i for i,v in enumerate(selected)}
 maximum=0.;queries=[]
 for qi,q in qm.iterrows():
  qr=q.to_dict();qr['e']=qr['capture_e'];qr['n']=qr['capture_n'];qr['comparisons']=[]
  for vi,v in enumerate(VARIANTS):
   candidates=[]
   for ri,r in enumerate(RADII):
    ci=int(ids[qi,vi,ri])
    if ci<0:candidates.append(dict(radius_km=r/1000,capture_id=None,eligible_count=int(counts[qi,vi,ri])));continue
    row=m.loc[ci].to_dict();dx=sx[index[ci]]-qx[qi];exact=float(dx@dx);maximum=max(maximum,abs(exact-dist[qi,vi,ri]))
    row.update(e=row['capture_e'],n=row['capture_n'],radius_km=r/1000,profile_distance=np.sqrt(exact),geographic_distance_km=float(np.hypot(row['capture_e']-q.capture_e,row['capture_n']-q.capture_n)/1000),eligible_count=int(counts[qi,vi,ri]))
    assert ci!=q.capture_id and not (q.group_id>=0 and row['group_id']==q.group_id)
    candidates.append(row)
   qr['comparisons'].append(dict(label=v,candidates=candidates))
  qr['candidates']=qr['comparisons'][0]['candidates'];queries.append(qr)
 if maximum>1e-10:raise ValueError('Selected pair direct recomputation differs')
 np.savez_compressed(out/'RESULTS.npz',query_capture_id=qm.capture_id.to_numpy(),distance_squared=dist,candidate_id=ids,eligible_count=counts,radii_m=RADII,variants=VARIANTS)
 write(out/'REVIEW_INPUT.json',dict(schema='direct-recurrence-review-input-v1',model=b['model'],metric='Native full-profile distance to the closest other capture outside its known acquisition group and the stated geographic radius; lower means closer, not a probability.',selection=read(out/'QUERY.json')['selection'],queries=queries))
 sm.to_parquet(out/'selected_metadata.parquet',index=False);np.save(out/'selected_profiles.npy',sx.astype(np.float32))
 write(out/'RESULTS.json',dict(schema='direct-recurrence-full-reference-v1',complete=True,queries=len(qm),random_queries=int(qm.query_random.sum()),gallery_queries=int(qm.query_gallery.sum()),source_captures=total,inside_captures=inside,source_shards=len(b['shards']),compute_seconds=seconds,maximum_selected_pair_squared_distance_error=maximum,unique_counterparts=len(selected),inputs_sha256=sha(out/'INPUTS.json'),results_sha256=sha(out/'RESULTS.npz'),scope='Bounded query panel, every Swiss supported reference capture; no national query-map release and no perceptual sameness claim.'))
 log('complete',**read(out/'RESULTS.json'))

def main():
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=OUT);p.add_argument('--prepare',action='store_true');p.add_argument('--threads',type=int,default=12);p.add_argument('--block',type=int,default=8192);p.add_argument('--max-shards',type=int);a=p.parse_args()
 with threadpool_limits(limits=a.threads):
  if a.prepare:prepare(a.output)
  else:scan(a.output,a.threads,a.block,a.max_shards)
if __name__=='__main__':main()
