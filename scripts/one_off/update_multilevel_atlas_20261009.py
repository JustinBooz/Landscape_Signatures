#!/usr/bin/env python3
"""Versioned downstream products of the frozen multilevel release; CPU, resumable.
Equal recorded-capture weight; 1km LV95 display aggregation, not study eligibility.
No word derivation and no model refit. All 2112 coordinates retained.
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','8')
from pathlib import Path
import json, hashlib, time
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from map_input_cache_20261009 import input_path
ROOT=Path('/home/jubooz/landscape_signatures')
REL=Path('/media/jubooz/EXTERNAL_1/mlaxes_local2048_release_20261007')
OUT=Path(os.environ.get('MAP_OUTPUT','/media/jubooz/EXTERNAL_3/multilevel_atlas_20261009'))
GRID=int(os.environ.get('MAP_GRID_M','1000'))
THREADS=int(os.environ.get('MAP_THREADS','8'))
assert GRID in (500,1000)
def score_path(source):
 source=Path(source)
 cache=os.environ.get('MAP_SCORE_CACHE')
 if not cache:return source
 dest=Path(cache)/source.name;receipt=dest.with_suffix('.json')
 record=json.loads(receipt.read_text());entry=record['source'];ss=source.stat();ds=dest.stat()
 assert Path(entry['path']).resolve()==source.resolve()
 assert ss.st_size==entry['bytes'] and ss.st_mtime_ns==entry['mtime_ns']
 assert ds.st_size==entry['bytes'] and ds.st_mtime_ns==record['cache_mtime_ns']
 return dest
OUT.mkdir(exist_ok=True,parents=True)
def savej(p,d):
 p=Path(p);tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(d,indent=2));tmp.replace(p)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def aggregate():
 manifest=json.loads((REL/'release/places/places.json').read_text())
 identity={'model':manifest['model'],'places_sha256':sha(REL/'release/places/places.json'),'scores_sha256':sha(REL/'release/scores.json'),'grid_m':GRID,'weight':'equal recorded capture','axes':manifest['axes']}
 if (OUT/'identity.json').exists():assert json.loads((OUT/'identity.json').read_text())==identity
 else:savej(OUT/'identity.json',identity)
 if (OUT/'aggregate.done.json').exists():return
 meta=pd.read_parquet(input_path(manifest['metadata']),columns=['capture_id','capture_e','capture_n','source_code','year','capture_supported','independent_support_eligible'])
 assert meta.capture_id.is_unique
 meta=meta.set_index('capture_id')
 valid=np.isfinite(meta.capture_e)&np.isfinite(meta.capture_n)&meta.capture_supported
 # Swiss national display window; every exclusion counted. Not a corpus/study filter.
 valid &= meta.capture_e.between(2480000,2840000)&meta.capture_n.between(1070000,1310000)
 keys=np.floor(meta.loc[valid,['capture_e','capture_n']].to_numpy()/GRID).astype('int64')
 unique,inverse=np.unique(keys,axis=0,return_inverse=True)
 grid=np.full(len(meta),-1,dtype='int32');grid[np.flatnonzero(valid)]=inverse
 meta['grid']=grid
 n=len(unique);k=manifest['axes']
 cp=OUT/'checkpoint.npz'
 if cp.exists():
  z=np.load(cp);start=int(z['next']);count=z['count'];total=z['total'];square=z['square'];pred=z['pred'];verified=z['verified']
 else:
  start=0;count=np.zeros(n,np.int64);verified=count.copy();total=np.zeros((n,k),np.float64);square=total.copy();pred=total.copy()
 sources={}
 for s,g in meta.loc[valid].groupby('source_code'):sources[str(s)]=np.bincount(g.grid,minlength=n).tolist()
 for j in range(start,len(manifest['observed_shards'])):
  z=np.load(input_path(manifest['observed_shards'][j]));ids=z['capture_id'];m=meta.loc[ids];good=m.grid.to_numpy()>=0;gi=m.grid.to_numpy()[good]
  x=np.load(score_path(str(z['mean_path'])),mmap_mode='r')[good].astype(np.float64)
  assert x.shape[1]==k and np.isfinite(x).all()
  local,li=np.unique(gi,return_inverse=True)
  a=csr_matrix((np.ones(len(gi)),(li,np.arange(len(gi)))),shape=(len(local),len(gi)))
  total[local]+=a@x;square[local]+=a@(x*x);count+=np.bincount(gi,minlength=n)
  verified+=np.bincount(gi,weights=m.independent_support_eligible.to_numpy()[good],minlength=n).astype(np.int64)
  p=np.load(input_path(manifest['place_predictions'][j]));assert np.array_equal(p['capture_id'],ids)
  y=p['scores'][good].astype(np.float64);assert np.isfinite(y).all();pred[local]+=a@y
  print(json.dumps({'stage':'aggregate','shard':j+1,'of':len(manifest['observed_shards']),'captures':int(count.sum())}),flush=True)
  if (j+1)%64==0 or j+1==len(manifest['observed_shards']):
   tmp=OUT/'checkpoint.tmp.npz';np.savez(tmp,next=j+1,count=count,total=total,square=square,pred=pred,verified=verified);tmp.replace(cp)
 used=count>0
 mean=total[used]/count[used,None];var=np.maximum(0,square[used]/count[used,None]-mean*mean);prediction=pred[used]/count[used,None]
 np.save(OUT/'observed.npy',mean.astype('float32'));np.save(OUT/'within_cell_variance.npy',var.astype('float32'));np.save(OUT/'predicted.npy',prediction.astype('float32'))
 cells=pd.DataFrame({'e':unique[used,0]*GRID+GRID/2,'n':unique[used,1]*GRID+GRID/2,'captures':count[used],'verified_acquisition_captures':verified[used]})
 for s,v in sources.items():cells['source_'+s]=np.asarray(v)[used]
 cells.to_parquet(OUT/'cells.parquet',index=False)
 savej(OUT/'aggregate.done.json',dict(identity,cells=len(cells),captures=int(count.sum()),metadata_rows_unsupported_outside_window_or_missing=int((~valid).sum()),seconds=time.time(),predictions='mean of released intact-reference geographic predictions at observed capture coordinates; no invented unobserved raster values',variance='between recorded capture means within each display cell; not calibrated uncertainty'))
if __name__=='__main__':aggregate()

def derive():
 from sklearn.decomposition import PCA
 from scipy.stats import spearmanr,rankdata
 from scipy.spatial import cKDTree
 from sklearn.cluster import AgglomerativeClustering
 from sklearn.neighbors import kneighbors_graph
 if (OUT/'derive.done.json').exists():return
 cells=pd.read_parquet(OUT/'cells.parquet');x=np.load(OUT/'observed.npy');p=np.load(OUT/'predicted.npy');v=np.load(OUT/'within_cell_variance.npy')
 n,k=x.shape;xy=cells[['e','n']].to_numpy();public=OUT/'public';public.mkdir(exist_ok=True);(public/'axes').mkdir(exist_ok=True)
 # Every supported coordinate is retained in optional browser shards.
 if not (public/'locations.json').exists():
  pm=json.loads((REL/'release/places/places.json').read_text());loc=pd.read_parquet(input_path(pm['metadata']),columns=['capture_e','capture_n','capture_supported']);loc=loc[loc.capture_supported & np.isfinite(loc.capture_e) & np.isfinite(loc.capture_n)]
  cellkey=(cells.e.to_numpy()//GRID).astype('int64')*10000+(cells.n.to_numpy()//GRID).astype('int64');lookup=pd.Series(np.arange(n),index=cellkey)
  key=(loc.capture_e.to_numpy()//GRID).astype('int64')*10000+(loc.capture_n.to_numpy()//GRID).astype('int64');idx=lookup.reindex(key).to_numpy();ok=np.isfinite(idx);coords=loc.loc[ok,['capture_e','capture_n']].to_numpy();idx=idx[ok]
  names=[]
  for begin in range(0,len(coords),400000):
   name=f'locations_{begin//400000:03d}.bin';np.column_stack([coords[begin:begin+400000],idx[begin:begin+400000]]).astype('<f4').tofile(public/name);names.append(name)
  savej(public/'locations.json',{'captures':len(coords),'files':names,'layout':['e','n','cell_index'],'dtype':'little-endian float32','coordinate_precision':'up to 0.25 m at Swiss easting; display only','meaning':'actual supported capture positions; inherited cell colours are not extra independent observations'})
  del loc,coords,idx,lookup
 print('derive: input geometry and location delivery complete',flush=True)
 rng=np.random.default_rng(20261009)
 pairs=rng.integers(n,size=(2,10000));full=np.linalg.norm(x[pairs[0]]-x[pairs[1]],axis=1)
 if (OUT/'display_fidelity.json').exists():
  sketch=np.load(OUT/'display_sketch.npy');fidelity=json.loads((OUT/'display_fidelity.json').read_text())
 else:
  pc=PCA(n_components=min(128,n-1,k),svd_solver='randomized',random_state=20261009)
  sketch=pc.fit_transform(x).astype('float32');np.save(OUT/'display_sketch.npy',sketch);sketch.astype('<f4').tofile(public/'display_sketch.bin')
  fidelity={'dimensions':int(sketch.shape[1]),'three_colour_variance_fraction':float(pc.explained_variance_ratio_[:3].sum()),'variance_fraction':float(pc.explained_variance_ratio_.sum()),'pair_distance_spearman':float(spearmanr(full,np.linalg.norm(sketch[pairs[0]]-sketch[pairs[1]],axis=1)).statistic),'pairs':10000,'seed':20261009,'purpose':'browser display only; analyses below use all 2112 coordinates without eigenvalue reweighting'}
  savej(OUT/'display_fidelity.json',fidelity)
 summary=[]
 for a in range(k):
  data=np.column_stack([x[:,a],p[:,a],np.sqrt(v[:,a])]).astype('<f4');data.tofile(public/'axes'/f'{a}.bin')
  q=np.quantile(x[:,a],[.01,.1,.5,.9,.99]).tolist()
  summary.append({'axis':a+1,'quantiles':q,'mean':float(np.average(x[:,a],weights=cells.captures)),'cell_sd':float(x[:,a].std()),'between_cell_prediction_rmse':float(np.sqrt(np.mean((x[:,a]-p[:,a])**2)))})
 production=json.loads((REL/'production/final.json').read_text());model=json.loads((OUT/'identity.json').read_text())['model'];frozen=np.load(production['models'][model]['axes']['axes']);scene=np.asarray(frozen['scene_variance'],float)
 for axis,row in enumerate(summary):row['training_scene_variance']=float(scene[axis]);row['training_scene_variance_share']=float(scene[axis]/scene.sum())
 savej(public/'axes.json',summary)
 covariance=np.cov(x,rowvar=False);sd=np.sqrt(np.maximum(0,np.diag(covariance)));den=sd[:,None]*sd[None,:];correlation=np.divide(covariance,den,out=np.full_like(covariance,np.nan),where=den>0)
 np.save(OUT/'cell_axis_covariance.npy',covariance);correlation.astype('<f4').tofile(public/'axis_correlations.bin')
 savej(public/'axis_correlations.json',{'axes':k,'population':f'equal-weight observed {GRID}m cell profiles, all coordinates; feature-feature correlation, not a point-distance matrix','layout':'axis-major square matrix; little endian float32; NaN for constant axes'})
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 fig,ax=plt.subplots(1,2,figsize=(10,3.5));ax[0].semilogy(np.arange(1,k+1),scene/scene.sum());ax[0].set(xlabel='Frozen scene axis',ylabel='Share of training scene variance');ax[1].plot(np.arange(1,k+1),np.cumsum(scene)/scene.sum());ax[1].set(xlabel='Number of scene axes',ylabel='Cumulative training scene variance');fig.tight_layout();fig.savefig(public/'scene_spectrum.svg');plt.close(fig)
 print('derive: axes, spectrum and feature correlations complete',flush=True)
 # Source coverage never masquerades as independent acquisition replication.
 source_cols=[c for c in cells if c.startswith('source_')];source=cells[source_cols].to_numpy();dominant=source.argmax(1)
 support=np.column_stack([xy,cells.captures,cells.verified_acquisition_captures,dominant]).astype('<f4');support.tofile(public/'cells.bin')
 colour=sketch[:,:3];low,high=np.quantile(colour,[.02,.98],axis=0);rgb=np.clip((colour-low)/np.maximum(high-low,1e-12),0,1)
 rgb.astype('<f4').tofile(public/'colours.bin')
 # Spatially constrained Ward hierarchy: exploratory summary of the continuum.
 region_receipts=[];labels={}
 for nn in [4,8,16]:
  graph=kneighbors_graph(xy,min(nn,n-1),include_self=False);graph=graph.maximum(graph.T)
  # Explicit sparse bridges prevent sklearn from allocating dense cross-component distances.
  from scipy.sparse.csgraph import connected_components
  nc,component=connected_components(graph,directed=False)
  bridges=[]
  if nc>1:
   largest=int(np.argmax(np.bincount(component)));base=np.flatnonzero(component==largest);tree0=cKDTree(xy[base]);graph=graph.tolil()
   for group in range(nc):
    if group==largest:continue
    members=np.flatnonzero(component==group);distance,nearest=tree0.query(xy[members]);j=int(np.argmin(distance));u=int(members[j]);w=int(base[nearest[j]]);graph[u,w]=graph[w,u]=1;bridges.append(float(distance[j]))
   graph=graph.tocsr()
  assert connected_components(graph,directed=False)[0]==1
  if (OUT/f'hierarchy_k{nn}.npz').exists():
   saved=np.load(OUT/f'hierarchy_k{nn}.npz');children=saved['children']
  else:
   fit=AgglomerativeClustering(n_clusters=None,distance_threshold=0,connectivity=graph,linkage='ward',compute_full_tree=True).fit(x);children=fit.children_
   np.savez(OUT/f'hierarchy_k{nn}.npz',children=children,distances=fit.distances_)
  print('derive: hierarchy',nn,'complete',flush=True)
  from sklearn.cluster._agglomerative import _hc_cut
  for cut in [8,16,32,64]:
   lab=_hc_cut(cut,children,n).astype('<i4');lab.tofile(public/f'regions_{nn}_{cut}.bin');labels[nn,cut]=lab
  region_receipts.append({'spatial_neighbors':nn,'component_bridges_m':bridges,'bridge_rule':'nearest cell pair from each component to the largest component; sparse KD-tree search','cuts':[8,16,32,64],'status':'exploratory spatially constrained Ward summaries; no stability or discrete-type claim'})
 from sklearn.metrics import adjusted_rand_score
 region_sensitivity={str(c):{str(nn):float(adjusted_rand_score(labels[8,c],labels[nn,c])) for nn in [4,16]} for c in [8,16,32,64]}
 # Exact full-profile candidate distances through FAISS, bounded query batches.
 import faiss
 faiss.omp_set_num_threads(THREADS)
 if os.environ.get('MAP_GPU_DEVICE') is not None:
  from map_gpu_search_20261009 import MultiGpuFlatSearch
  devices=[int(d) for d in os.environ['MAP_GPU_DEVICE'].split(',')]
  index=MultiGpuFlatSearch(x,devices)
  print('recurrence: bounded FP32 GPU flat search, TF32 disabled',flush=True)
 else:
  index=faiss.IndexFlatL2(k);index.add(np.ascontiguousarray(x))
 radii=[20000,50000,100000,150000];neighbor_ranks=[1,5,20];rec=np.full((n,4,3),np.nan,np.float32);analogue=np.full((n,4,3),-1,np.int32);cross=rec.copy()
 next_query=0
 if (OUT/'recurrence_checkpoint.npz').exists():
  checkpoint=np.load(OUT/'recurrence_checkpoint.npz');rec=checkpoint['distance'];analogue=checkpoint['analogue'];cross=checkpoint['cross'];next_query=int(checkpoint['next_query']);assert rec.shape==(n,4,3)
 for start in range(next_query,n,64):
  ids=np.arange(start,min(start+64,n));needed=min(4096,n-1)
  dist,near=index.search(np.ascontiguousarray(x[ids]),needed)
  spatial=np.linalg.norm(xy[ids,None,:]-xy[near],axis=2)
  for j,r in enumerate(radii):
   eligible=spatial>=r
   for selected,out in [(eligible,rec),(eligible & (dominant[ids,None]!=dominant[near]),cross)]:
    positions=np.where(selected,np.arange(needed)[None,:],needed)
    kth=[rank-1 for rank in neighbor_ranks];ordered=np.partition(positions,kth,axis=1)[:,kth]
    for ri in range(3):
     first=ordered[:,ri];ok=first<needed
     out[ids[ok],j,ri]=np.sqrt(np.maximum(0,dist[ok,first[ok]]))
     if out is rec:analogue[ids[ok],j,ri]=near[ok,first[ok]]
  if start%1024==0 or start+64>=n:
   temp=OUT/'recurrence_checkpoint.tmp.npz';np.savez(temp,distance=rec,analogue=analogue,cross=cross,next_query=min(n,start+64));temp.replace(OUT/'recurrence_checkpoint.npz');print('recurrence',start,n,flush=True)
 np.savez(OUT/'recurrence.npz',distance=rec,analogue=analogue,cross_dominant_source_distance=cross,radii=radii,neighbor_ranks=neighbor_ranks)
 ranks=np.full_like(rec,np.nan)
 for j in range(4):
  for ri in range(3):
   ok=np.isfinite(rec[:,j,ri]);ranks[ok,j,ri]=1-(rankdata(rec[ok,j,ri])-1)/max(1,int(ok.sum())-1)
 np.column_stack([rec.reshape(n,-1),ranks.reshape(n,-1),cross.reshape(n,-1)]).astype('<f4').tofile(public/'recurrence.bin');analogue.astype('<i4').tofile(public/'analogues.bin')
 # Neighborhoods here are grid-centre summaries, explicitly distinct from exact capture-radius study estimates.
 tree=cKDTree(xy);neighborhood=[]
 for radius in [2000,4000,8000]:
  lists=tree.query_ball_point(xy,radius);rr=np.repeat(np.arange(n),[len(t) for t in lists]);cc=np.concatenate(lists);w=cells.captures.to_numpy()[cc].astype(float)
  a=csr_matrix((w,(rr,cc)),shape=(n,n));mass=np.asarray(a.sum(1)).ravel();mu=(a@x)/mass[:,None]
  second=(a@(v+x*x))/mass[:,None];dispersion=np.maximum(0,second-mu*mu).sum(1)
  np.savez(OUT/f'neighborhood_grid_{radius}.npz',mean=mu.astype('float32'),total_variance=dispersion.astype('float32'),capture_mass=mass)
  neighborhood.append({'radius_m':radius,'units':f'{GRID}m cell centres','exact_capture_radius':False})
 savej(public/'manifest.json',{'model':json.loads((OUT/'identity.json').read_text())['model'],'generation':f'multilevel_{GRID}m_20261009','cells':n,'axes':k,'captures':int(cells.captures.sum()),'grid_m':GRID,'cells_layout':['e','n','captures','verified_acquisition_captures','dominant_source_index'],'source_codes':source_cols,'axis_layout':['observed_capture_mean','predicted_intact_reference_mean','between_capture_sd'],'dtype':'little endian float32, row-major','fidelity':fidelity,'regions':region_receipts,'region_sensitivity':region_sensitivity,'recurrence_radii_m':radii,'recurrence_neighbor_ranks':neighbor_ranks,'recurrence_layout':'per cell: 12 distances, 12 resemblance ranks, 12 cross-dominant-source distances; each block radius-major then neighbor rank','recurrence':'exact eligible 1st/5th/20th nearest match when found among the first 4096 exact visual neighbors; otherwise unresolved, not absence; equal grid-cell comparison; cross-source means different dominant source, not verified independence','recurrence_finite_counts':np.isfinite(rec).sum(0).tolist(),'recurrence_cross_source_finite_counts':np.isfinite(cross).sum(0).tolist(),'neighborhoods':neighborhood,'limitations':['Axis names supplied separately by the characterization work.','Place-error calibration remains deferred.','Observed and predicted values use different footprints; their difference is not calibrated predictive error.','These grid products do not replace every canonical coordinate in the study candidate frame.','No temporal homogenization or human-perception claim.']})
 savej(OUT/'derive.done.json',{'finished':time.time(),'fidelity':fidelity,'cells':n,'axes':k})
