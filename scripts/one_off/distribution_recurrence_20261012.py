#!/usr/bin/env python3
"""Checkpointed distribution recurrence of every frozen recorded capture.

Gaussian kernel features precede geographic averaging. This changes the
estimand from closeness of area means to closeness of empirical distributions.
No backbone/model refit, GPU, persistent all-pairs matrix or source exclusion.
Run production only through _gated_run.sh (16 GiB; 12 CPU threads).
"""
from __future__ import annotations
import argparse, fcntl, hashlib, json, os, shutil, time
from pathlib import Path
os.environ.setdefault('OPENBLAS_NUM_THREADS','12')
os.environ.setdefault('OMP_NUM_THREADS','12')
os.environ.setdefault('MKL_NUM_THREADS','12')
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.stats import spearmanr
from scipy.spatial.distance import cdist
from numba import njit, prange, set_num_threads
from threadpoolctl import threadpool_limits
import faiss

ROOT=Path('/home/jubooz/landscape_signatures')
SOURCE=Path('/media/jubooz/DISK_4/multilevel_maps_500m_20261009')
NATIVE=Path('/media/jubooz/DISK_4/multilevel_axis_display_50m_20261011')
OUT=Path('/media/jubooz/DISK_4/distribution_recurrence_20261012')
MODEL='9cccd25cb95570f75faa3edb8a9c27758342b907a4432e4f9a48af210dd1d475'
SEED=20261012; FREQUENCIES=512; AXES=2112; N=112698; CAPTURES=9570939
RADII=np.array([20000,50000,100000,150000],dtype='i8'); RANKS=np.array([1,5,20],dtype='i8')
FAMILY=['google','mapillary','apple','commons','flickr']; SOURCE_FAMILY=np.array([0,1,1,2,3,4,1,1],dtype='i1')
MISSING=np.iinfo('u4').max
CONFIG=dict(algorithm='distribution-rff-separated-flat-v1',seed=SEED,frequencies=FREQUENCIES,
 axes=AXES,radii_m=RADII.tolist(),ranks=RANKS.tolist(),separation_m=10000,
 bandwidth_pairs=10000,bandwidth_spatial_strata=[50,40],split='verified-whole-group-hash',
 bandwidth_scales=[1.,.5,2.],feature_layout='cos512-then-sin512',initial_candidates=2048)

def log(event,**x): print(json.dumps(dict(event=event,time=time.strftime('%Y-%m-%dT%H:%M:%S%z'),**x)),flush=True)
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  while b:=f.read(8<<20):h.update(b)
 return h.hexdigest()
def savej(p,x):
 p=Path(p);q=p.with_name(p.name+'.tmp');q.write_text(json.dumps(x,indent=2,allow_nan=False));q.replace(p)
def loadj(p):return json.loads(Path(p).read_text())
def saven(p,x):
 p=Path(p);q=p.with_name(p.name+'.tmp')
 with q.open('wb') as f:np.save(f,x,allow_pickle=False);f.flush();os.fsync(f.fileno())
 q.replace(p)
def savez(p,**x):
 p=Path(p);q=p.with_name(p.name+'.tmp')
 with q.open('wb') as f:np.savez(f,**x);f.flush();os.fsync(f.fileno())
 q.replace(p)
def statok(p,expected):
 s=Path(p).stat();assert s.st_size==expected['bytes'] and s.st_mtime_ns==expected['mtime_ns'],str(p)
def mix(a):
 a=np.asarray(a,dtype='u8').copy()
 with np.errstate(over='ignore'):
  a+=np.uint64(0x9e3779b97f4a7c15);a=(a^(a>>30))*np.uint64(0xbf58476d1ce4e5b9);a=(a^(a>>27))*np.uint64(0x94d049bb133111eb)
 return a^(a>>31)
def receipt(p):return dict(path=str(p),bytes=Path(p).stat().st_size,sha256=sha(p))
def bind():
 p=loadj(NATIVE/'observed/PLAN.json');b=p['binding'];assert b['model']==MODEL and b['axes']==AXES and sum(s['rows'] for s in b['shards'])==CAPTURES
 for s in b['shards']:
  statok(s['mean'],s['mean_identity']);statok(s['shard'],s['shard_identity'])
  a=np.load(s['mean'],mmap_mode='r');assert a.shape==(s['rows'],AXES) and a.dtype==np.float32
 return p

def prepare(out):
 plan=bind();b=plan['binding'];out.mkdir(parents=True,exist_ok=True)
 if (out/'PREPARED.json').exists():
  r=loadj(out/'PREPARED.json');assert r['source_binding_sha256']==plan['binding_sha256'] and r['config']==CONFIG
  for name,row in r['files'].items():assert sha(out/name)==row['sha256']
  return r
 assert sha(b['metadata'])==b['metadata_sha256'];g=loadj(NATIVE/'GEOMETRY.json')
 for name in ['cell_ids','capture_id_to_cellindex']:
  assert sha(NATIVE/(name+'.npy'))==g['files'][name]['sha256']
 cells=pd.read_parquet(SOURCE/'cells.parquet');assert len(cells)==N
 ids50=np.load(NATIVE/'cell_ids.npy',mmap_mode='r').astype('i8');idmap=np.load(NATIVE/'capture_id_to_cellindex.npy',mmap_mode='r')
 keys=(cells.e.to_numpy().astype('i8')//500)*10000+cells.n.to_numpy().astype('i8')//500
 key50=((49600+ids50%7200)//10)*10000+(21400+ids50//7200)//10
 order=np.argsort(keys);pos=np.searchsorted(keys[order],key50);assert np.array_equal(keys[order][pos],key50)
 native_to_area=order[pos].astype('u4')
 cols=['capture_id','group_id','source_code','independent_support_eligible']
 meta=pd.read_parquet(b['metadata'],columns=cols);ids=meta.capture_id.to_numpy();assert len(ids)==CAPTURES and meta.capture_id.is_unique
 native=idmap[ids];assert np.all(native!=MISSING)
 area=native_to_area[native];assert np.array_equal(np.bincount(area,minlength=N),cells.captures.to_numpy())
 source=meta.source_code.to_numpy();assert np.all((source>=0)&(source<8))
 src_counts=np.bincount(area.astype('i8')*8+source,minlength=N*8).reshape(N,8)
 assert np.array_equal(src_counts,cells[[f'source_{i}' for i in range(8)]].to_numpy())
 group=meta.group_id.to_numpy();eligible=meta.independent_support_eligible.to_numpy()&(group>=0)
 verified=np.bincount(area[eligible],minlength=N);assert np.array_equal(verified,cells.verified_acquisition_captures.to_numpy())
 family_counts=np.zeros((N,len(FAMILY)),dtype='i8')
 for i in range(8):family_counts[:,SOURCE_FAMILY[i]]+=src_counts[:,i]
 # Hash each WHOLE registered dependence group. Unresolved acquisition rows
 # still contribute to the main estimate but do not manufacture split evidence.
 split=np.full(len(ids),-1,dtype='i1');split[eligible]=(mix(group[eligible].astype('u8')^np.uint64(SEED))&1).astype('i1')
 domain=len(idmap);byid=np.full(domain,MISSING,dtype='u4');byid[ids]=area
 splitid=np.full(domain,-1,dtype='i1');splitid[ids]=split
 sourceid=np.full(domain,-1,dtype='i1');sourceid[ids]=source
 groupbase=int(group.max())+1
 allg=group>=0;group_keys=area[allg].astype('i8')*groupbase+group[allg]
 gc=np.bincount(np.unique(group_keys)//groupbase,minlength=N)
 vg=np.bincount(np.unique(area[eligible].astype('i8')*groupbase+group[eligible])//groupbase,minlength=N)
 splitcounts=np.zeros((N,2),dtype='i8')
 for j in range(2):splitcounts[:,j]=np.bincount(area[split==j],minlength=N)
 # Lowest hash selects one recorded capture per area independent of concepts.
 hashed=mix(ids.astype('u8')^np.uint64(SEED));minimum=np.full(N,np.iinfo('u8').max,dtype='u8');np.minimum.at(minimum,area,hashed)
 chosen=hashed==minimum[area];representatives=np.full(N,-1,dtype='i8');representatives[area[chosen]]=ids[chosen];assert np.all(representatives>=0)
 # Spatial panel uses one area from each occupied 50x40 national stratum.
 # This is a panel selector only, never the analytical geography.
 e=cells.e.to_numpy();north=cells.n.to_numpy();tile=np.minimum(49,((e-e.min())/(e.max()-e.min()+1)*50).astype(int))+50*np.minimum(39,((north-north.min())/(north.max()-north.min()+1)*40).astype(int))
 aorder=np.lexsort((mix(np.arange(N,dtype='u8')^np.uint64(SEED)),tile));_,first=np.unique(tile[aorder],return_index=True);panel_areas=np.sort(aorder[first]);assert len(panel_areas)<=2000
 panel_ids=representatives[panel_areas];panel=np.empty((len(panel_ids),AXES),dtype='f4');found=np.zeros(len(panel_ids),bool)
 # Small exact-kernel panel: up to128 deterministic captures from each of64
 # spread-out panel areas; approximation evidence only, not corpus selection.
 check_areas=panel_areas[np.linspace(0,len(panel_areas)-1,min(64,len(panel_areas)),dtype=int)]
 checkids=[];checkrows=[]
 for a in check_areas:
  m=np.flatnonzero(area==a);selected=m[np.argsort(hashed[m])[:128]];checkids.extend(ids[selected]);checkrows.extend([int(a)]*len(selected))
 checkids=np.asarray(checkids,dtype='i8');checkrows=np.asarray(checkrows,dtype='i4');checkx=np.empty((len(checkids),AXES),dtype='f4');foundcheck=np.zeros(len(checkids),bool)
 for s in b['shards']:
  assert sha(s['shard'])==s['shard_sha256']
  with np.load(s['shard']) as z:si=z['capture_id']
  x=np.load(s['mean'],mmap_mode='r')
  for target,output,seen in [(panel_ids,panel,found),(checkids,checkx,foundcheck)]:
   loc=np.searchsorted(si,target);ok=loc<len(si);ok[ok]&=si[loc[ok]]==target[ok];output[ok]=x[loc[ok]];seen[ok]=True
 assert found.all() and foundcheck.all() and np.isfinite(panel).all()
 rng=np.random.default_rng(SEED);left=rng.integers(0,len(panel),size=10000);right=rng.integers(0,len(panel)-1,size=10000);right+=right>=left
 pdist=np.sqrt(np.square(panel[left].astype('f8')-panel[right]).sum(1));sigma=float(np.median(pdist));assert sigma>0
 weights=np.random.default_rng(SEED).standard_normal((AXES,FREQUENCIES)).astype('f4')
 for name,a in [('capture_to_area.npy',byid),('capture_split.npy',splitid),('capture_source.npy',sourceid),('native50m_to_area.npy',native_to_area),('weights.npy',weights),('panel_profiles.npy',panel),('panel_areas.npy',panel_areas),('panel_capture_ids.npy',panel_ids),('kernel_panel_profiles.npy',checkx),('kernel_panel_area.npy',checkrows),('kernel_panel_capture_ids.npy',checkids),('representative_capture_ids.npy',representatives)]:saven(out/name,a)
 savez(out/'support_prepared.npz',capture_count=cells.captures.to_numpy(),verified_capture_count=verified,group_count=gc,verified_group_count=vg,split_count=splitcounts,family_count=family_counts,source_count=src_counts,dominant_family=family_counts.argmax(1).astype('i1'))
 shutil.copyfile(SOURCE/'cells.parquet',out/'cells.parquet')
 files={p.name:receipt(p) for p in out.glob('*.npy')};files['support_prepared.npz']=receipt(out/'support_prepared.npz');files['cells.parquet']=receipt(out/'cells.parquet')
 r=dict(schema='distribution-recurrence-preparation-v1',model=MODEL,source_binding_sha256=plan['binding_sha256'],source_plan=receipt(NATIVE/'observed/PLAN.json'),metadata_sha256=b['metadata_sha256'],source_geometry=receipt(NATIVE/'GEOMETRY.json'),rows=N,captures=CAPTURES,axes=AXES,seed=SEED,frequencies=FREQUENCIES,real_features=2*FREQUENCIES,sigma=sigma,bandwidth_panel=dict(areas=len(panel),pairs=len(pdist),selector='one lowest-hash area in each occupied50x40 spatial stratum; one lowest-hash capture per area;10000 seeded non-self profile pairs',pair_distance_quantiles=np.quantile(pdist,[0,.1,.5,.9,1]).tolist()),family_names=FAMILY,source_family=SOURCE_FAMILY.tolist(),files=files)
 r['config']=CONFIG;r['producer_sha256']=sha(__file__)
 savej(out/'PREPARED.json',r);log('prepared',sigma=sigma,panel_areas=len(panel),captures=CAPTURES,rows=N)
 return r

def feature(x,w,sigma):
 phase=x@w/sigma
 return np.concatenate((np.cos(phase),np.sin(phase)),axis=1).astype('f4')/np.sqrt(w.shape[1])

def checkpoint(out,next_shard,sums,split_sums,counts,splitcounts,seen,binding):
 folder=out/f'checkpoint_{next_shard:03d}_{time.time_ns()}';temp=out/f'.checkpoint_{next_shard:03d}.tmp'
 if temp.exists():shutil.rmtree(temp)
 temp.mkdir()
 for name,a in [('sums.npy',sums),('split_sums.npy',split_sums),('counts.npy',counts),('split_counts.npy',splitcounts),('seen.npy',seen)]:saven(temp/name,a)
 files={p.name:receipt(p) for p in temp.iterdir()};savej(temp/'STATE.json',dict(next_shard=next_shard,binding=binding,files=files))
 temp.replace(folder);savej(out/'CURRENT.json',dict(folder=folder.name,next_shard=next_shard,binding=binding))
 for old in out.glob('checkpoint_*'):
  if old!=folder:shutil.rmtree(old)
 log('aggregate_checkpoint',next_shard=next_shard,captures=int(counts.sum()))

def aggregate(out,prep,threads):
 if (out/'AGGREGATED.json').exists():
  r=loadj(out/'AGGREGATED.json');assert r['binding']==sha(out/'PREPARED.json')
  for name,row in r['files'].items():assert sha(out/name)==row['sha256']
  return r
 plan=bind();b=plan['binding'];binding=sha(out/'PREPARED.json');w=np.load(out/'weights.npy');toarea=np.load(out/'capture_to_area.npy',mmap_mode='r');splits=np.load(out/'capture_split.npy',mmap_mode='r');expected=np.load(out/'support_prepared.npz')
 if (out/'CURRENT.json').exists():
  cur=loadj(out/'CURRENT.json');assert cur['binding']==binding;folder=out/cur['folder'];state=loadj(folder/'STATE.json');assert state['binding']==binding
  arrays=[]
  for name in ['sums.npy','split_sums.npy','counts.npy','split_counts.npy','seen.npy']:
   assert sha(folder/name)==state['files'][name]['sha256'];arrays.append(np.load(folder/name))
  sums,split_sums,counts,splitcounts,seen=arrays;start=cur['next_shard']
 else:
  sums=np.zeros((3,N,2*FREQUENCIES),dtype='f8');split_sums=np.zeros((2,N,2*FREQUENCIES),dtype='f8');counts=np.zeros(N,dtype='i8');splitcounts=np.zeros((N,2),dtype='i8');seen=np.zeros(len(toarea),bool);start=0
 t0=time.monotonic();log('aggregate_start',resume_shard=start,threads=threads,accumulator_gib=(sums.nbytes+split_sums.nbytes)/2**30)
 for j,s in enumerate(b['shards'][start:],start):
  statok(s['mean'],s['mean_identity']);assert sha(s['mean'])==s['mean_sha256'];assert sha(s['shard'])==s['shard_sha256']
  with np.load(s['shard']) as z:ids=z['capture_id']
  assert not seen[ids].any();groups=toarea[ids];assert np.all(groups!=MISSING)
  x=np.load(s['mean'],mmap_mode='r')
  for st in range(0,len(ids),4096):
   en=min(len(ids),st+4096);gid=groups[st:en];xx=np.asarray(x[st:en]);assert np.isfinite(xx).all()
   unique,inverse=np.unique(gid,return_inverse=True);a=csr_matrix((np.ones(len(gid)),(inverse,np.arange(len(gid)))),shape=(len(unique),len(gid)))
   phase=xx@w/prep['sigma']
   main=None
   for bidx,scale in enumerate([1.,.5,2.]):
    f=np.concatenate((np.cos(phase/scale),np.sin(phase/scale)),axis=1).astype('f4')/np.sqrt(FREQUENCIES)
    sums[bidx,unique]+=a@f
    if bidx==0:main=f
   split=splits[ids[st:en]]
   for half in range(2):
    good=split==half
    if good.any():
     u,iv=np.unique(gid[good],return_inverse=True);red=csr_matrix((np.ones(good.sum()),(iv,np.flatnonzero(good))),shape=(len(u),len(gid)))
     split_sums[half,u]+=red@main;splitcounts[:,half]+=np.bincount(gid[good],minlength=N)
   counts+=np.bincount(gid,minlength=N)
  seen[ids]=True
  if (j+1)%8==0:log('aggregate_progress',shard=j+1,of=len(b['shards']),captures=int(counts.sum()),elapsed_s=round(time.monotonic()-t0,1))
  if (j+1)%64==0 or j+1==len(b['shards']):checkpoint(out,j+1,sums,split_sums,counts,splitcounts,seen,binding)
 assert int(seen.sum())==CAPTURES and np.array_equal(counts,expected['capture_count']) and np.array_equal(splitcounts,expected['split_count'])
 for k,name in enumerate(['sigma','sigma_half','sigma_double']):saven(out/f'sketches_{name}.npy',(sums[k]/counts[:,None]).astype('f4'))
 valid=(splitcounts>0).all(1);splitdist=np.full(N,np.nan,dtype='f4');splitmeans=[]
 for half in range(2):
  mean=np.full((N,2*FREQUENCIES),np.nan,dtype='f4');good=splitcounts[:,half]>0;mean[good]=(split_sums[half,good]/splitcounts[good,half,None]).astype('f4');saven(out/f'split_{half}.npy',mean);splitmeans.append(mean)
 splitdist[valid]=np.sqrt(np.square(splitmeans[0][valid]-splitmeans[1][valid]).sum(1))
 savez(out/'support.npz',**{k:expected[k] for k in expected.files},split_distance=splitdist,split_supported=valid)
 r=dict(complete=True,model=MODEL,binding=binding,captures=int(counts.sum()),rows=N,all_capture_counts_equal=True,all_source_counts_conserved=True,all_group_split_counts_equal=True,split_supported_areas=int(valid.sum()),elapsed_s=time.monotonic()-t0,files={p.name:receipt(p) for p in list(out.glob('sketches_*.npy'))+list(out.glob('split_?.npy'))+[out/'support.npz']})
 savej(out/'AGGREGATED.json',r);log('aggregate_complete',elapsed_s=round(r['elapsed_s'],1),split_supported_areas=r['split_supported_areas']);return r

@njit(cache=True,parallel=True)
def pick_candidates(candidate_ids,candidate_d2,query_ids,xy,family,radii,separation):
 b=len(query_ids);chosen=np.full((b,2,4,20),-1,np.int32);dd=np.full((b,2,4,20),np.nan,np.float32);found=np.zeros((b,2,4),np.int32)
 for qi in prange(b):
  q=query_ids[qi]
  for pos in range(candidate_ids.shape[1]):
   dest=candidate_ids[qi,pos]
   if dest<0:continue
   dgeo=(xy[q,0]-xy[dest,0])**2+(xy[q,1]-xy[dest,1])**2
   for variant in range(2):
    if variant==1 and family[q]==family[dest]:continue
    for r in range(4):
     if found[qi,variant,r]>=20 or dgeo<radii[r]**2:continue
     good=True
     for z in range(found[qi,variant,r]):
      old=chosen[qi,variant,r,z]
      if (xy[old,0]-xy[dest,0])**2+(xy[old,1]-xy[dest,1])**2<separation**2:good=False;break
     if good:
      slot=found[qi,variant,r];chosen[qi,variant,r,slot]=dest;dd[qi,variant,r,slot]=np.sqrt(max(0.,candidate_d2[qi,pos]));found[qi,variant,r]+=1
   if np.min(found[qi])==20:break
 return chosen,dd,found

def query_matches(index,x,query_ids,xy,family,initial=2048):
 count=min(initial,len(x));pending=np.arange(len(query_ids));selected=np.full((len(query_ids),2,4,20),-1,dtype='i4');distance=np.full(selected.shape,np.nan,dtype='f4');searched=np.zeros(len(query_ids),dtype='i4')
 while len(pending):
  values,neighbors=index.search(np.asarray(x[query_ids[pending]],dtype='f4'),count)
  # Reproducible index tie rule within the computed exact flat-search prefix.
  order=np.lexsort((neighbors,values),axis=1);neighbors=np.take_along_axis(neighbors,order,1);values=np.take_along_axis(values,order,1)
  ids,dist,nfound=pick_candidates(neighbors,values,query_ids[pending],xy,family,RADII,10000.)
  selected[pending]=ids;distance[pending]=dist;searched[pending]=count
  more=(nfound<20).any(axis=(1,2))
  # If the twentieth accepted match ties the prefix edge, include all ties.
  edge=np.sqrt(np.maximum(0,values[:,-1]));more|=np.any(np.isfinite(dist[:,:,:,-1])&(dist[:,:,:,-1]>=edge[:,None,None]),axis=(1,2))
  if count==len(x):break
  pending=pending[more];count=min(len(x),count*2)
 return selected,distance,searched

def search(out,threads):
 if (out/'SEARCHED.json').exists():
  r=loadj(out/'SEARCHED.json');assert r['binding']==sha(out/'AGGREGATED.json') and r['config']==CONFIG
  for name,row in r['files'].items():assert sha(out/name)==row['sha256']
  return r
 x=np.load(out/'sketches_sigma.npy');cells=pd.read_parquet(out/'cells.parquet');xy=cells[['e','n']].to_numpy('f8');family=np.load(out/'support.npz')['dominant_family'];binding=sha(out/'AGGREGATED.json')
 index=faiss.IndexFlatL2(x.shape[1]);index.add(x);faiss.omp_set_num_threads(threads)
 cp=out/'search_checkpoint.npz'
 if cp.exists():
  z=np.load(cp);assert str(z['binding'])==binding;chosen=z['chosen'];dd=z['distances'];searched=z['candidate_count'];start=int(z['next_row'])
 else:chosen=np.full((N,2,4,20),-1,dtype='i4');dd=np.full(chosen.shape,np.nan,dtype='f4');searched=np.zeros(N,dtype='i4');start=0
 t0=time.monotonic();log('search_start',resume_row=start,rows=N,features=x.shape[1],threads=threads)
 for st in range(start,N,128):
  en=min(N,st+128);ids=np.arange(st,en,dtype='i8');chosen[st:en],dd[st:en],searched[st:en]=query_matches(index,x,ids,xy,family)
  if (st//128)%8==0:log('search_progress',rows=en,of=N,elapsed_s=round(time.monotonic()-t0,1),max_candidates=int(searched[st:en].max()))
  if en%2048==0 or en==N:savez(cp,binding=np.array(binding),chosen=chosen,distances=dd,candidate_count=searched,next_row=en)
 pick=RANKS-1
 savez(out/'recurrence_distribution.npz',distance=dd[:,0][:,:,pick],analogue=chosen[:,0][:,:,pick],cross_family_distance=dd[:,1][:,:,pick],cross_family_analogue=chosen[:,1][:,:,pick],radii=RADII,neighbor_ranks=RANKS,selected_destinations=chosen[:,0],cross_selected_destinations=chosen[:,1],selected_distances=dd[:,0],cross_selected_distances=dd[:,1],candidate_count=searched)
 r=dict(complete=True,model=MODEL,binding=binding,rows=N,features=x.shape[1],algorithm='FAISS IndexFlatL2 exact float32 sketch search; prefix2048 doubled until all separated matches found or population exhausted; ties at prefix edge expanded',radii_m=RADII.tolist(),destination_separation_m=10000,neighbor_ranks=RANKS.tolist(),missing_all=np.isnan(dd[:,0][:,:,pick]).sum(0).tolist(),missing_cross_family=np.isnan(dd[:,1][:,:,pick]).sum(0).tolist(),candidate_counts_quantiles=np.quantile(searched,[0,.5,.9,.99,1]).tolist(),elapsed_s=time.monotonic()-t0,files={'recurrence_distribution.npz':receipt(out/'recurrence_distribution.npz')})
 r['config']=CONFIG
 savej(out/'SEARCHED.json',r);log('search_complete',elapsed_s=round(r['elapsed_s'],1),missing_all=r['missing_all']);return r

def synthetic(out):
 rng=np.random.default_rng(SEED);w=rng.normal(size=(2,FREQUENCIES)).astype('f4');a=np.array([[-1.,0],[1.,0]],dtype='f4');b=np.zeros((2,2),dtype='f4')
 fa=feature(a,w,1.);fb=feature(b,w,1.);dist=float(np.linalg.norm(fa.mean(0)-fb.mean(0)));exact=1.5+.5*np.exp(-2)-2*np.exp(-.5)
 assert np.allclose(a.mean(0),b.mean(0)) and dist>.25 and abs(dist**2-exact)<.08
 assert np.allclose(fa.mean(0),np.tile(fa,(5,1)).mean(0),atol=1e-7)
 assert np.allclose((fa*fa).sum(1),1,atol=1e-6)
 xy=np.column_stack(([0.,25000,26000,40000,60000,170000],[0.]*6));cand=np.tile(np.arange(6),(1,1)).astype('i8');d2=np.arange(6,dtype='f4')[None,:];family=np.array([0,0,1,1,0,1],dtype='i1')
 chosen,dd,found=pick_candidates(cand,d2,np.array([0]),xy,family,RADII,10000.)
 assert chosen[0,0,0,:4].tolist()==[1,3,4,5] and chosen[0,1,0,:3].tolist()==[2,3,5]
 assert chosen[0,0,3,0]==5 and found[0,0,3]==1
 r=dict(passed=True,model=MODEL,equal_means_distinct_distributions=dict(raw_mean_distance=0.,feature_distance=dist,exact_gaussian_distance=float(np.sqrt(exact))),repeated_empirical_distribution_invariant=True,paired_feature_unit_norm=True,geographic_exclusion_and_destination_separation=True,cross_family_filter=True,insufficient_candidates_remain_missing=True)
 savej(out/'SYNTHETIC.json',r);log('synthetic_passed',mixture_distance=dist);return r

def evidence(out,prep,threads):
 w=np.load(out/'weights.npy');px=np.load(out/'kernel_panel_profiles.npy');pa=np.load(out/'kernel_panel_area.npy');areas=np.unique(pa);sigma=prep['sigma']
 panel_features={scale:feature(px,w,sigma*scale) for scale in [1.,.5,2.]};groups={int(a):np.flatnonzero(pa==a) for a in areas}
 means={scale:{a:features[idx].mean(0,dtype='f8') for a,idx in groups.items()} for scale,features in panel_features.items()}
 independent_w=np.random.default_rng(SEED+1).standard_normal(w.shape).astype('f4')
 independent_f=feature(px,independent_w,sigma)
 independent_means={a:independent_f[idx].mean(0,dtype='f8') for a,idx in groups.items()}
 self_kernel={};pairs=[]
 for a,ids in groups.items():
  d=cdist(px[ids].astype('f8'),px[ids].astype('f8'),'sqeuclidean')
  for scale in [1.,.5,2.]:self_kernel[(a,scale)]=float(np.exp(-d/(2*(sigma*scale)**2)).mean())
 for i,a in enumerate(areas):
  b=areas[(i+max(1,len(areas)//3))%len(areas)];d=cdist(px[groups[int(a)]].astype('f8'),px[groups[int(b)]].astype('f8'),'sqeuclidean');row=dict(a=int(a),b=int(b),captures_a=len(groups[int(a)]),captures_b=len(groups[int(b)]),values={})
  for scale in [1.,.5,2.]:
   exact=max(0.,self_kernel[(int(a),scale)]+self_kernel[(int(b),scale)]-2*np.exp(-d/(2*(sigma*scale)**2)).mean());delta=means[scale][int(a)]-means[scale][int(b)];rff=float(delta@delta)
   half=np.concatenate((delta[:FREQUENCIES//2],delta[FREQUENCIES:FREQUENCIES+FREQUENCIES//2]))*np.sqrt(2)
   row['values'][str(scale)]=dict(exact_squared=float(exact),rff_squared=rff,nested_squared=float(half@half))
  independent_delta=independent_means[int(a)]-independent_means[int(b)]
  row['independent_seed_squared']=float(independent_delta@independent_delta)
  pairs.append(row)
 kernel={}
 for scale in [1.,.5,2.]:
  ex=np.array([p['values'][str(scale)]['exact_squared'] for p in pairs]);full=np.array([p['values'][str(scale)]['rff_squared'] for p in pairs]);half=np.array([p['values'][str(scale)]['nested_squared'] for p in pairs])
  kernel[str(scale)]=dict(pairs=len(pairs),captures_per_area_max=int(max(len(v) for v in groups.values())),full_mean_absolute_squared_error=float(np.abs(full-ex).mean()),full_max_absolute_squared_error=float(np.abs(full-ex).max()),nested_mean_absolute_squared_error=float(np.abs(half-ex).mean()),rho_full_exact=float(spearmanr(ex,full).statistic),rho_nested_exact=float(spearmanr(ex,half).statistic))
 log('kernel_evidence_complete',summary=kernel)
 full=np.load(out/'sketches_sigma.npy');cells=pd.read_parquet(out/'cells.parquet');xy=cells[['e','n']].to_numpy('f8');family=np.load(out/'support.npz')['dominant_family'];query=areas.astype('i8');rec=np.load(out/'recurrence_distribution.npz');reference=rec['distance'][query];refdest=rec['selected_destinations'][query]
 sensitivity={}
 for name in ['nested256','sigma_half','sigma_double']:
  if name=='nested256':xx=np.ascontiguousarray(np.concatenate((full[:,:FREQUENCIES//2],full[:,FREQUENCIES:FREQUENCIES+FREQUENCIES//2]),axis=1)*np.sqrt(2),dtype='f4')
  else:xx=np.load(out/f'sketches_{name}.npy')
  index=faiss.IndexFlatL2(xx.shape[1]);index.add(xx);ids,ds,counts=query_matches(index,xx,query,xy,family);cmp=ds[:,0][:,:,RANKS-1];good=np.isfinite(reference)&np.isfinite(cmp)
  overlaps=[]
  for i in range(len(query)):
   for r in range(4):
    aa=set(refdest[i,r][refdest[i,r]>=0].tolist());bb=set(ids[i,0,r][ids[i,0,r]>=0].tolist())
    if aa and bb:overlaps.append(len(aa&bb)/len(aa|bb))
  settings=[]
  for ri,radius in enumerate(RADII):
   for ki,rank in enumerate(RANKS):
    mask=good[:,ri,ki];aa=reference[mask,ri,ki];bb=cmp[mask,ri,ki]
    correlation=float(spearmanr(aa,bb).statistic) if len(aa)>2 and np.ptp(aa)>0 and np.ptp(bb)>0 else None
    settings.append(dict(radius_m=int(radius),rank=int(rank),queries=len(aa),rho_distance=correlation,median_absolute_distance_change=float(np.median(np.abs(aa-bb))) if len(aa) else None))
  sensitivity[name]=dict(queries=len(query),finite_comparisons=int(good.sum()),rho_distance=float(spearmanr(reference[good],cmp[good]).statistic),median_absolute_distance_change=float(np.median(np.abs(reference[good]-cmp[good]))),mean_selected20_jaccard=float(np.mean(overlaps)),candidate_max=int(counts.max()),by_radius_rank=settings)
  log('sensitivity_complete',variant=name,**sensitivity[name]);del xx,index
 # Independent float64 check of a bounded exact sketch-search prefix. This
 # audits float32 numerical ranking, not the Gaussian-kernel approximation.
 numerical=[]
 for q in query[:8]:
  f64=full.astype('f8');dd=np.square(f64-f64[q]).sum(1);del f64
  ordering=np.lexsort((np.arange(N),dd));candidate=ordering[None,:].astype('i8');d2=dd[ordering][None,:]
  chosen,dist,found=pick_candidates(candidate,d2,np.array([q]),xy,family,RADII,10000.)
  original=rec['selected_destinations'][q];ok=np.isfinite(rec['distance'][q])&np.isfinite(dist[0,0][:,RANKS-1]);error=np.abs(rec['distance'][q][ok]-dist[0,0][:,RANKS-1][ok])
  numerical.append(dict(query=int(q),selected_ids_identical=bool(np.array_equal(original,chosen[0,0])),max_distance_difference=float(error.max()) if len(error) else 0.))
 ex=np.array([p['values']['1.0']['exact_squared'] for p in pairs]);independent=np.array([p['independent_seed_squared'] for p in pairs])
 independent_summary=dict(seed=SEED+1,pairs=len(pairs),mean_absolute_squared_error=float(np.abs(independent-ex).mean()),rho_exact=float(spearmanr(ex,independent).statistic),scope='Independent frequencies on the bounded pair panel only; no second all-capture aggregation')
 result=dict(model=MODEL,complete=True,kernel_panel=kernel,kernel_pairs=pairs,independent_seed_panel=independent_summary,nearest_match_sensitivity=sensitivity,float64_search_panel=numerical,qualification='Finite random features approximate a Gaussian kernel; exhaustive FAISS search is exact only in the stored float32 sketch space. Panels quantify approximation, not automatic certification. Kernel pair checks use up to128 captures per selected area; whole-corpus aggregation uses all captures. Spatially separated destinations and group splits do not prove independent landscapes;10km is an explicit scaffold and no separation sensitivity is claimed.')
 savej(out/'APPROXIMATION_EVIDENCE.json',result);return result

def finalize(out,prep):
 ag=loadj(out/'AGGREGATED.json');se=loadj(out/'SEARCHED.json');ev=loadj(out/'APPROXIMATION_EVIDENCE.json');sy=loadj(out/'SYNTHETIC.json')
 assert all(r.get('complete',r.get('passed',False)) for r in [ag,se,ev,sy]);assert ag['model']==se['model']==ev['model']==sy['model']==MODEL
 rec=np.load(out/'recurrence_distribution.npz');cells=pd.read_parquet(out/'cells.parquet');xy=cells[['e','n']].to_numpy('f8');support=np.load(out/'support.npz');family=support['dominant_family']
 for name,cross in [('selected_destinations',False),('cross_selected_destinations',True)]:
  ids=rec[name]
  for r,rad in enumerate(RADII):
   for k in range(20):
    good=ids[:,r,k]>=0;q=np.flatnonzero(good);dest=ids[good,r,k];assert np.all(np.square(xy[q]-xy[dest]).sum(1)>=rad*rad)
    if cross:assert np.all(family[q]!=family[dest])
    for j in range(k):
     other=ids[good,r,j];assert np.all(other>=0) and np.all(np.square(xy[dest]-xy[other]).sum(1)>=10000**2)
 assert int(support['capture_count'].sum())==CAPTURES
 files={p.name:receipt(p) for p in [out/'cells.parquet',out/'recurrence_distribution.npz',out/'support.npz',out/'PREPARED.json',out/'AGGREGATED.json',out/'SEARCHED.json',out/'APPROXIMATION_EVIDENCE.json',out/'SYNTHETIC.json']}
 r=dict(schema='distribution-recurrence-rff-v1',complete=True,model=MODEL,rows=N,captures=CAPTURES,axes=AXES,frequencies=FREQUENCIES,real_features=2*FREQUENCIES,seed=SEED,source_binding_sha256=prep['source_binding_sha256'],sigma=prep['sigma'],radii_m=RADII.tolist(),neighbor_ranks=RANKS.tolist(),destination_separation_m=10000,family_names=FAMILY,source_family=SOURCE_FAMILY.tolist(),crs='EPSG:2056',analysis_spacing_m=500,recipe='z(x)=[cos(xW/sigma),sin(xW/sigma)]/sqrt(512), W iid N(0,1). Equal-recorded-capture empirical feature means; Euclidean distance between area feature means. Transform each full2112capture profile BEFORE averaging.',meaning='Recurrence of empirical distributions of recorded-capture profiles, not proximity of original area means; not temporal change or validated perceived sameness.',search=se,checks=dict(all_captures_once=True,all_authoritative_area_counts_equal=True,all_source_counts_conserved=True,all_saved_matches_respect_radius_and_mutual_separation=True,cross_family_uses_provider_families=True,whole_registered_group_split=True,unsupported_splits_missing=True,synthetic_passed=True),limitations=['Finite Gaussian-feature approximation; evidence is measured and no automatic accuracy certification is claimed.','Empirical distribution distances retain finite-sample error; no clipped unbiased-distance correction is used for ranking.','One-capture areas remain visible but cannot describe a rich local distribution or supply split corroboration.','Split distance compares two disjoint sets of verified acquisition groups, with their observed support; it is not a formal confidence interval.','500 m is the retained analytical area; native50m/capture points are display locations, not finer inference.','The10km destination separation is an explicit comparison scaffold, not proof of independence.','Different provider family and acquisition splits diagnose capture effects without removing all such effects.','Recorded-capture profiles already average supported directional views; this analysis preserves between-capture distributions, not unavailable within-capture distributions.'],files=files,producer_sha256=sha(__file__))
 savej(out/'DISTRIBUTION_RECURRENCE.json',r);log('complete',output=str(out),captures=CAPTURES,rows=N);return r

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,default=OUT);p.add_argument('--threads',type=int,default=12);p.add_argument('--stage',choices=['all','prepare','aggregate','search','evidence'],default='all');args=p.parse_args();args.out.mkdir(parents=True,exist_ok=True)
 lock=(args.out/'.producer.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 faiss.omp_set_num_threads(args.threads);set_num_threads(args.threads);threadpool_limits(limits=args.threads)
 synthetic(args.out);prep=prepare(args.out)
 if args.stage=='prepare':return
 if args.stage in ['all','aggregate']:aggregate(args.out,prep,args.threads)
 if args.stage=='aggregate':return
 if args.stage in ['all','search']:search(args.out,args.threads)
 if args.stage=='search':return
 evidence(args.out,prep,args.threads);finalize(args.out,prep)
if __name__=='__main__':main()
