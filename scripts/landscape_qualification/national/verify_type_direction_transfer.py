#!/usr/bin/env python3
"""Separate covariance-eigenprojector check; shared accepted E3 population loader only."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='8'
import json, sys, hashlib, resource, time
from pathlib import Path
import numpy as np
from scipy.linalg import eigh, svdvals
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits
sys.path.insert(0, '/home/jubooz/landscape_signatures/scripts/landscape_qualification/national')
import e3_feasibility_benchmark as loader
from type_direction_transfer import _RuntimeGuard

def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''): h.update(b)
 return h.hexdigest()

def covariance_basis(a):
 m=a.mean(0); z=a-m
 ev,v=eigh(z.T@z,check_finite=True)
 s=svdvals(z,check_finite=True)
 rank=int((s > np.finfo(float).eps*max(z.shape)*s[0]).sum()) if len(s) and s[0] else 0
 return v[:,::-1],m,rank

def close(a,b,label):
 if not np.isclose(a,b,rtol=2e-8,atol=2e-12):
  raise AssertionError(f'{label}: {a} != {b}')
 return abs(float(a)-float(b))

def main():
 base=Path(sys.argv[1]); out=base/'independent'; out.mkdir(exist_ok=False)
 t=time.monotonic(); resource.setrlimit(resource.RLIMIT_CPU,(110,110))
 with _RuntimeGuard(out),threadpool_limits(limits=8):
  candidate=base/'main'/'result.json'; r=json.loads(candidate.read_text())
  paths=[loader.DEFAULT_FIELDS/n for n in ('count.npy','sums.npy','lattice.npz')]+[loader.DEFAULT_MEMBERSHIP]
  pre={p.name:sha(p) for p in paths}; assert pre==loader.EXPECTED_SHA256==r['source_sha256']
  xy,y,lab,names,pop=loader.load_inputs(loader.DEFAULT_FIELDS,loader.DEFAULT_MEMBERSHIP)
  assert (len(y),len(names),y.shape[1])==(23991,39,256)
  block=np.floor((xy-np.array([2483.,1072.]))/20).astype(np.int64)
  fold=(block[:,0]*1000003+block[:,1]*9176)%3
  records={(a['fold'],a['category'],a['rank']):a for a in r['type_fold_rank_records']}
  assert len(records)==468
  energies={k:[] for k in (1,4,16,64)}; maxerr=0.; blocks_checked=0; unsupported=0
  for f in range(3):
   te=fold==f; dist=cKDTree(xy[te]).query(xy,k=1,workers=1)[0]; tr=(~te)&(dist>=2.)
   pb,_,prank=covariance_basis(y[tr])
   for c in range(39):
    a=tr&(lab==c); b=te&(lab==c); ntr=int(a.sum()); nte=int(b.sum())
    lb,mu,lrank=covariance_basis(y[a]) if ntr else (None,None,0)
    nbtr=len(np.unique(block[a],axis=0)); nbte=len(np.unique(block[b],axis=0))
    z=y[b]-mu if ntr else None
    for k in (1,4,16,64):
     rec=records[f,c,k]
     assert (ntr,nte,nbtr,nbte,lrank,prank)==(rec['train_cells'],rec['test_cells'],rec['train_blocks'],rec['test_blocks'],rec['local_numerical_rank'],rec['pooled_numerical_rank'])
     support=(ntr>=k+1 and nte>=2 and nbtr>=2 and nbte>=2 and lrank>=k and prank>=k)
     e=float(np.einsum('ij,ij->',z,z)) if support else 0.
     support=support and e>0
     assert bool(rec['supported'])==support
     if not support:
      assert rec['supported_test_cells']==0; unsupported+=1; continue
     l=float(np.einsum('ij,ij->',z@lb[:,:k],z@lb[:,:k])); p=float(np.einsum('ij,ij->',z@pb[:,:k],z@pb[:,:k]))
     for label,x,expected in [('E',e,rec['total_test_energy']),('L',l,rec['local_projection_energy']),('P',p,rec['pooled_projection_energy']),('Lres',e-l,rec['local_residual_energy']),('Pres',e-p,rec['pooled_residual_energy'])]: maxerr=max(maxerr,close(x,expected,f'{f}/{c}/{k}/{label}'))
     br={(d['block_x'],d['block_y']):d for d in rec['test_block_energy_sums']}
     assert len(br)==nbte
     for coord,d in br.items():
      zz=z[np.all(block[b]==coord,axis=1)]; assert len(zz)==d['test_cells']
      for label,x in [('test_energy',np.sum(zz**2)),('local_projection_energy',np.sum((zz@lb[:,:k])**2)),('pooled_projection_energy',np.sum((zz@pb[:,:k])**2))]: maxerr=max(maxerr,close(x,d[label],f'block {f}/{c}/{k}/{coord}/{label}'))
      blocks_checked+=1
     energies[k].append((f,c,l,p,e))
  for agg in r['aggregates']:
   k=agg['rank']; rows=energies[k]; totals=np.array([v[2:] for v in rows]).sum(0); L,P,E=totals
   for key,x in [('pooled_local_fraction',L/E),('pooled_national_fraction',P/E),('pooled_local_minus_pooled_fraction',(L-P)/E),('pooled_local_minus_pooled_energy',L-P),('pooled_test_energy',E)]: maxerr=max(maxerr,close(x,agg[key],key))
   eq=[]; complete=[]; cov={}
   for c in range(39):
    rr=[v for v in rows if v[1]==c]
    if not rr: continue
    a=np.array([v[2:] for v in rr]).sum(0); eq.append(a[:2]/a[2]); cov[str(c)]=len(rr)
    if len(rr)==3: complete.append(a[:2]/a[2])
   assert cov==agg['equal_type_coverage_by_type']
   for prefix,vals in [('equal_type_supported',eq),('equal_type_complete_all_folds',complete)]:
    assert len(vals)==agg[prefix+'_count']
    if vals:
     v=np.mean(vals,axis=0)
     for suffix,x in [('local_fraction',v[0]),('pooled_fraction',v[1]),('local_minus_pooled_fraction',v[0]-v[1])]: maxerr=max(maxerr,close(x,agg[prefix+'_'+suffix],prefix+suffix))
  post={p.name:sha(p) for p in paths}; assert pre==post
  result=dict(status='verified_all_468_type_fold_rank_records',population=pop,supported_records=sum(map(len,energies.values())),unsupported_records=unsupported,block_energy_records_checked=blocks_checked,max_absolute_energy_or_ratio_difference=maxerr,tolerance=dict(rtol=2e-8,atol=2e-12),candidate_sha256=sha(candidate),source_sha256=pre,implementation_sha256=sha(__file__),shared_loader_sha256=sha(loader.__file__),verification='Independent covariance eigendecomposition, explicit projection energies, independently coded fold/buffer/aggregation; shared previously validated E3 population loader and resource guard',named_source_read_bound_bytes=3*sum(p.stat().st_size for p in paths),elapsed_seconds=time.monotonic()-t,peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
  (out/'result.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
  print(json.dumps(result))
if __name__=='__main__': main()
