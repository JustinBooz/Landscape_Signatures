from pathlib import Path
import json, hashlib
import numpy as np
import pandas as pd
import shapely
from shapely.geometry import shape
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits

root=Path('/home/jubooz/landscape_signatures')
out=Path('/media/jubooz/DISK_4/visual_tolerance_recurrence_20261013')
part=out/'parts/000.npz'
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def read(p):return json.load(open(p))
def statok(path, bound):
 s=Path(path).stat();assert (s.st_size,s.st_mtime_ns)==(bound['bytes'],bound['mtime_ns'])
assert part.exists(),'First output part is not ready'
plan=read(out/'PLAN.json');prepared=read(out/'PREPARED.json')
source=read(plan['source_plan']['path']);binding=source['binding'];shard=binding['shards'][0]
assert sha(plan['source_plan']['path'])==plan['source_plan']['sha256']
assert source['binding_sha256']==plan['source_binding_sha256']
assert plan['axes']==binding['axes']==2112
assert plan['model']==binding['model']=='9cccd25cb95570f75faa3edb8a9c27758342b907a4432e4f9a48af210dd1d475'
assert sha(plan['producer']['path'])==plan['producer']['sha256']
assert prepared['identity_hash']==sha(out/'PLAN.json')
for name in ['reference16384.npy','reference16384.parquet']:
 assert sha(out/name)==prepared['files'][name]['sha256']
rec=read(out/'parts/000.json');assert rec['identity_hash']==sha(out/'PLAN.json')
assert sha(part)==rec['sha256']
statok(shard['mean'],shard['mean_identity']);statok(shard['shard'],shard['shard_identity'])
assert sha(shard['receipt'])==shard['receipt_sha256']
assert read(shard['receipt'])['sha256']==shard['mean_sha256']
assert sha(shard['shard'])==shard['shard_sha256']
with np.load(shard['shard']) as z:ids=z['capture_id'].astype('i8')
selection=sorted(range(len(ids)),key=lambda i:(hashlib.sha256(f'independent-part-review-20261013:{int(ids[i])}'.encode()).digest(),int(ids[i])))[:64]
selection=np.array(selection)
qids=ids[selection]
x=np.load(shard['mean'],mmap_mode='r');assert x.shape==(len(ids),2112);assert x.dtype==np.float32
q=np.array(x[selection],dtype='f8')
statok(binding['metadata'],binding['metadata_identity'])
cols=['capture_id','capture_e','capture_n','group_id','source_code','capture_track','independent_support_eligible']
qm=pd.read_parquet(binding['metadata'],columns=cols,filters=[('capture_id','in',qids.tolist())]).set_index('capture_id').loc[qids].reset_index()
xy=qm[['capture_e','capture_n']].to_numpy('f8')
rmeta=pd.read_parquet(out/'reference16384.parquet').iloc[:8192]
rx=np.load(out/'reference16384.npy',mmap_mode='r')[:8192].astype('f8')
rxy=rmeta[['capture_e','capture_n']].to_numpy('f8')
assert rmeta.capture_id.is_unique and len(rx)==8192 and rx.shape[1]==2112
assert sha(plan['swiss_domain']['path'])==plan['swiss_domain']['sha256']
poly=shape(read(plan['swiss_domain']['path'])['geometry'])
inside=shapely.intersects_xy(poly,xy[:,0],xy[:,1]);assert shapely.intersects_xy(poly,rxy[:,0],rxy[:,1]).all()
with np.load(part) as z:
 assert np.array_equal(z['capture_id'],ids)
 assert np.array_equal(z['e'][selection],xy[:,0]) and np.array_equal(z['n'][selection],xy[:,1])
 assert np.array_equal(z['inside_domain'][selection],inside)
 for col in ['group_id','source_code','capture_track','independent_support_eligible']:
  assert np.array_equal(z[col][selection],qm[col].to_numpy())
 actual=z['affinity'][selection,4,1].astype('f8')
 actualess=z['ess'][selection,4,1].astype('f8')
 actualse=z['se'][selection,4,1].astype('f8')
 actualcount=z['reference_count'][selection,1]
 assert np.isnan(z['affinity'][selection][~inside]).all()
 assert np.all(z['reference_count'][selection][~inside]==0)
with threadpool_limits(limits=2):d2=cdist(q,rx,'sqeuclidean')
geo2=np.square(xy[:,None]-rxy).sum(2)
qg=qm.group_id.to_numpy('i8');rg=rmeta.group_id.to_numpy('i8');rid=rmeta.capture_id.to_numpy('i8')
allowed=(qids[:,None]!=rid[None])&~((qg[:,None]>=0)&(rg[None]>=0)&(qg[:,None]==rg[None]))
allowed &= geo2 >= plan['radii_m'][1]**2
counts=allowed.sum(1);counts[~inside]=0
assert np.array_equal(counts,actualcount)
a=np.exp(-np.log(2)*d2/plan['tau'][4]**2)
scores=np.full(64,np.nan);ess=np.full(64,np.nan);se=np.full(64,np.nan)
for j in np.flatnonzero(inside):
 w=a[j,allowed[j]];scores[j]=w.mean();ess[j]=w.sum()**2/np.square(w).sum();se[j]=w.std(ddof=1)/np.sqrt(len(w))
error=np.abs(scores[inside]-actual[inside]);eess=np.abs(ess[inside]-actualess[inside]);ese=np.abs(se[inside]-actualse[inside])
assert error.max()<5e-7
assert eess.max()<.005
assert ese.max()<1e-7
summary={'complete':True,'model':plan['model'],'source_plan_sha256':sha(plan['source_plan']['path']),'scoring_plan_sha256':sha(out/'PLAN.json'),'part_sha256':sha(part),'query_count':64,'query_selector':'Lowest SHA256 of independent-part-review-20261013:<capture_id>, capture-ID tie break, in original first shard','capture_ids':qids.tolist(),'in_domain':int(inside.sum()),'out_of_domain':int((~inside).sum()),'all_part_ids_match_native_shard':True,'all_selected_coordinates_groups_sources_tracks_exact':True,'reference_files_bound_and_all_in_domain':True,'all_2112_coordinates_used':True,'no_large_source_array_copy_or_rehash':True,'default_tau':plan['tau'][4],'radius_km':plan['radii_m'][1]/1000,'float64_affinity_error':{'mean':float(error.mean()),'max':float(error.max())},'float64_ess_error':{'mean':float(eess.mean()),'max':float(eess.max())},'float64_se_error':{'mean':float(ese.mean()),'max':float(ese.max())},'eligible_reference_counts_match':True,'out_of_domain_nan_and_zero_support_verified':True,'range_of_default_scores':[float(np.nanmin(scores)),float(np.nanmax(scores))]}
Path('/tmp/visual_recurrence_first_part_review.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps(summary,indent=2))
