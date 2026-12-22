#!/usr/bin/env python3
"""Current-model region campaign. Per-level primary/diagnostic checkpoints; no model refit."""
from pathlib import Path
import argparse,json,time,hashlib,sys,os
import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
ROOT=Path(__file__).resolve().parents[2]
OUT=Path(os.environ.get('REGION_OUTPUT','/media/jubooz/DISK_4/multilevel_regions_20261009'))
MODEL='9cccd25cb95570f75faa3edb8a9c27758342b907a4432e4f9a48af210dd1d475'
SEED=20261009

def savej(p,obj):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix('.tmp');t.write_text(json.dumps(obj,indent=2,default=lambda x:x.tolist() if hasattr(x,'tolist') else str(x)));t.replace(p)
def savez(p,**values):
 p=Path(p);tmp=p.with_suffix('.tmp.npz');np.savez(tmp,**values);tmp.replace(p)
def binding(job):
 scope=OUT/'scopes'/job['scope']
 paths=[OUT/'READY.json',scope/'geometry.json',scope/'groups.npz',Path(__file__),Path(__file__).with_name('multilevel_region_engine_20261009.py')]
 return dict(model=MODEL,job=job,inputs={str(p.relative_to(OUT)) if p.is_relative_to(OUT) else p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})

def load_scope(scope):
 from multilevel_region_engine_20261009 import GroupData
 g=json.loads((scope/'geometry.json').read_text());z=np.load(scope/'groups.npz');s=np.load(scope/'sums.npy',mmap_mode='r')
 d=GroupData(z['cell_ids'],z['source_codes'],z['count'],s,**{k:g[k] for k in ('H','W','cell_m','x0','y0')})
 return d,g,z

def jobs():
 result=[]
 for n in [30,100,300,1000,3000,10000]:result.append(dict(scope='national',family='adaptive',level=n))
 for h in [1,2,3,5,7,10,15,20,30,50]:result.append(dict(scope='national',family='gaussian',level=h))
 catalog=json.loads((ROOT/'graph_pipeline/outputs_v2_vitl_sparse_atom_gram_20260925/spatial_regions_adaptive/major_city_catalog.json').read_text())
 for c in catalog['cities']:
  for n in [10,20,30,50,100,300,1000]:result.append(dict(scope=c['slug'],family='adaptive',level=n))
 return result

def jobdir(job):return OUT/'regions'/job['scope']/f"{job['family']}_{job['level']:05d}"
def field(d,g,job,weights=None,primary=None):
 import multilevel_region_engine_20261009 as E
 city=job['scope']!='national';mask=None
 if city:
  pad=int(round(7000/d.cell_m));mask=np.zeros((d.H,d.W),bool);mask[pad:d.H-pad,pad:d.W-pad]=True;mask=mask.ravel()
 if primary is not None:mask=None
 if job['family']=='adaptive':
  if city:
   radii=sorted(set([r for r in list(range(11))+[16,32,64,128] if (2*r+1)*d.cell_m<=6600]+[max(0,int(round((side/d.cell_m-1)/2))) for side in [100,300,500,900,1700,3300,6500]]))
  else:radii=[0,1,2,4,8]
  return E.adaptive_field(d,job['level'],max(radii),radii,weights=weights,fixed_radii=primary,analysis_mask=mask,axis_chunk=32,backend=os.environ.get('REGION_BACKEND','cpu'))
 return E.gaussian_field(d,job['level']*1000,min_support=1,weights=weights,selected_cells=None if primary is None else primary.cells,axis_chunk=32,backend=os.environ.get('REGION_BACKEND',f"cuda:{os.environ.get('REGION_GPU','0')}" if job['level']>=5 else 'cpu'))

def primary_metrics(dest,d,f,ks,labels):
 import pandas as pd
 from scipy.spatial import cKDTree
 n=len(f.cells);lut=np.full(d.H*d.W,-1,np.int32);lut[f.cells]=np.arange(n)
 grid=lut.reshape(d.H,d.W);edges=[]
 for dy,dx in [(0,1),(1,-1),(1,0),(1,1)]:
  y0=max(0,-dy);y1=min(d.H,d.H-dy);x0=max(0,-dx);x1=min(d.W,d.W-dx)
  a=grid[y0:y1,x0:x1].ravel();b=grid[y0+dy:y1+dy,x0+dx:x1+dx].ravel();ok=(a>=0)&(b>=0);edges.append((a[ok],b[ok]))
 pa=np.concatenate([a for a,b in edges]);pb=np.concatenate([b for a,b in edges]);dist=np.empty(len(pa),float)
 for start in range(0,len(pa),4096):
  a=f.values[pa[start:start+4096]].astype(float);b=f.values[pb[start:start+4096]].astype(float);dist[start:start+4096]=np.linalg.norm(a-b,axis=1)
 counts=np.bincount(d.cell_ids,weights=d.count,minlength=d.H*d.W)[f.cells]
 national=np.load(OUT/'scopes/national/groups.npz')
 corpus_mass=np.bincount(national['source_codes'],weights=national['count']);corpus_share=corpus_mass/corpus_mass.sum()
 rows=[]
 for k,lab in zip(ks,labels):
  nk=np.bincount(lab,minlength=k);captures=np.bincount(lab,weights=counts,minlength=k);different=lab[pa]!=lab[pb]
  sharp=float(dist[different].mean()/max(1e-12,dist[~different].mean())) if different.any() and (~different).any() else None
  rows.append(dict(K=k,cells=n,cells_min=int(nk.min()),cells_median=float(np.median(nk)),captures_min=float(captures.min()),captures_median=float(np.median(captures)),boundary_pairs=int(different.sum()),sharpness=sharp,observed_cells_share=float(f.observed.mean()),support_median=float(np.median(f.support))))
  if k in [5,10,20,50,100,200,500]:
   prof=np.zeros((k,f.values.shape[1]),float)
   for axis in range(f.values.shape[1]):prof[:,axis]=np.bincount(lab,weights=f.values[:,axis],minlength=k)/nk
   np.save(dest/f'profiles_K{k:04d}.npy',prof.astype('float32'))
   table=[]
   cell_label=np.full(d.H*d.W,-1,np.int32);cell_label[f.cells]=lab
   group_label=cell_label[d.cell_ids];inside=group_label>=0
   sources=np.unique(d.source_codes);source_mass=np.stack([np.bincount(group_label[inside & (d.source_codes==src)],weights=d.count[inside & (d.source_codes==src)],minlength=k) for src in sources],axis=1)
   edge_cells=np.concatenate([pa[different],pb[different]])
   edge_sum=np.bincount(edge_cells,weights=np.tile(dist[different],2),minlength=n);edge_count=np.bincount(edge_cells,minlength=n)
   cell_sharp=np.full(n,np.nan)
   if (~different).any():
    edge_ok=edge_count>0;cell_sharp[edge_ok]=edge_sum[edge_ok]/edge_count[edge_ok]/max(1e-12,dist[~different].mean())
   source_share=np.divide(source_mass,source_mass.sum(1)[:,None],out=np.full_like(source_mass,np.nan),where=source_mass.sum(1)[:,None]>0)
   savez(dest/f'source_profiles_K{k:04d}.npz',sources=sources,capture_mass=source_mass,share=source_share,corpus_share=corpus_share[sources])
   for r in range(k):
    q=lab==r;total=source_mass[r].sum();idx=int(source_mass[r].argmax())
    table.append(dict(region=r,cells=int(nk[r]),captures=float(captures[r]),observed_cells_share=float(f.observed[q].mean()),support_median=float(np.median(f.support[q])),radius_cells_median=float(np.median(f.radius_cells[q])),boundary_sharpness=float(np.nanmean(cell_sharp[q])) if np.isfinite(cell_sharp[q]).any() else None,dominant_source_code=int(sources[idx]) if total else None,dominant_source_share=float(source_mass[r,idx]/total) if total else None,dominant_source_corpus_share=float(corpus_share[sources[idx]]) if total else None))
   pd.DataFrame(table).to_parquet(dest/f'regions_K{k:04d}.parquet',index=False)
 pd.DataFrame(rows).to_parquet(dest/'levels.parquet',index=False)

def mainfit(job):
 import multilevel_region_engine_20261009 as E
 dest=jobdir(job);dest.mkdir(parents=True,exist_ok=True)
 bound=binding(job)
 for receipt in ['PRIMARY.json','UNAVAILABLE.json']:
  if (dest/receipt).exists():
   assert json.loads((dest/receipt).read_text())['binding']==bound,'Changed model/input/engine; use a new generation'
   return
 d,g,z=load_scope(OUT/'scopes'/job['scope']);t=time.time();f=field(d,g,job)
 city=job['scope']!='national';ks=list(range(2,501)) if city else list(range(2,201))
 ks=[k for k in ks if k<len(f.cells)]
 if not ks:savej(dest/'UNAVAILABLE.json',dict(reason='insufficient supported cells',cells=len(f.cells),job=job,binding=bound));return
 try:w=E.ward_hierarchy(f.values,f.cells,d.H,d.W,cell_m=d.cell_m,bridge_mode='error' if city else 'nearest_largest')
 except ValueError as exc:
  if 'disconnect' not in str(exc).lower():raise
  savej(dest/'UNAVAILABLE.json',dict(reason=str(exc),job=job,binding=bound));return
 labels=E.cut_children(w.children,len(f.cells),ks);labels=np.stack([labels[k] for k in ks])
 primary_metrics(dest,d,f,ks,labels)
 np.save(dest/'field.npy',f.values)
 savez(dest/'primary.npz',cells=f.cells,children=w.children,distances=w.distances,K=ks,labels=labels,radius=f.radius_cells,support=f.support,observed=f.observed)
 savej(dest/'geometry.json',dict(g,model=MODEL,family=job['family'],level=job['level'],radius_unit='cells',support_unit='effective recorded-capture mass, unit-peak Gaussian' if job['family']=='gaussian' else 'equal recorded captures',core_bounds=None if not city else [d.x0+7000,d.y0+7000,d.x0+d.W*d.cell_m-7000,d.y0+d.H*d.cell_m-7000],metric='Euclidean all2112 unwhitened scene axes; no extra eigenvalue weighting',components_before=w.components_before,component_sizes=w.component_sizes,bridges=w.bridges,method=f.method,parameters=f.parameters))
 savej(dest/'PRIMARY.json',dict(model=MODEL,job=job,binding=bound,cells=len(f.cells),K=ks,seconds=time.time()-t,diagnostics='pending',completed=time.time()))
 print(json.dumps(dict(stage='primary_complete',job=job,cells=len(f.cells),seconds=time.time()-t)),flush=True)

def match(main,other):
 good=other>=0
 if not good.any():return np.zeros(len(main),np.float32)
 tab=sparse.coo_matrix((np.ones(good.sum()),(main[good],other[good])),shape=(int(main.max())+1,int(other[good].max())+1)).tocsr()
 best=np.asarray(tab.argmax(axis=1)).ravel()
 return ((other==best[main])&good).astype(np.float32)

def diagnostics(job):
 import multilevel_region_engine_20261009 as E
 dest=jobdir(job)
 bound=binding(job)
 for receipt in ['DIAGNOSTICS.json','UNAVAILABLE.json']:
  if (dest/receipt).exists():
   assert json.loads((dest/receipt).read_text())['binding']==bound
   return
 assert (dest/'PRIMARY.json').exists()
 assert json.loads((dest/'PRIMARY.json').read_text())['binding']==bound
 d,g,z=load_scope(OUT/'scopes'/job['scope']);p=np.load(dest/'primary.npz');main=np.load(dest/'field.npy',mmap_mode='r');geom=json.loads((dest/'geometry.json').read_text())
 # Recompute primary footprint once; all variants use those exact footprints.
 primary=field(d,g,job);np.testing.assert_allclose(primary.values,main,rtol=2e-6,atol=1e-7);np.testing.assert_array_equal(primary.cells,p['cells']);np.testing.assert_array_equal(primary.radius_cells,p['radius']);np.testing.assert_allclose(primary.support,p['support'])
 ks=[k for k in ([5,10,20,50,100,200,500] if job['scope']!='national' else [5,10,20,50,100]) if k in p['K']]
 mainlabels={k:p['labels'][int(np.flatnonzero(p['K']==k)[0])] for k in ks}
 blocks=np.unique(z['block_ids']);bi=np.searchsorted(blocks,z['block_ids']);rng=np.random.default_rng(SEED);sources=np.unique(d.source_codes)
 variants=[]
 for b in range(20):
  if job['scope']=='national':mult=np.bincount(rng.integers(0,len(blocks),len(blocks)),minlength=len(blocks)).astype(float)
  else:mult=rng.exponential(size=len(blocks));mult/=mult.mean()
  variants.append((f'bootstrap_{b:02d}','bootstrap',mult[bi]))
 for s in sources:variants.append((f'holdout_{int(s)}','source_removal',(d.source_codes!=s).astype(float)))
 mass=np.bincount(d.source_codes,weights=d.count);eq=np.zeros_like(mass);eq[sources]=d.count.sum()/len(sources)/mass[sources]
 variants.append(('equal_sources','source_reweight',eq[d.source_codes]))
 # Explicit coordinate-standardization sensitivity only; raw geometry is primary.
 scale=np.maximum(np.std(main,axis=0,dtype=np.float64),1e-12)
 variants.append(('standardized_coordinates','coordinate_standardization',None))
 results=[]
 bound_text=json.dumps(bound,sort_keys=True)
 for name,family,weights in variants:
  vp=dest/'diagnostics'/f'{name}.npz';vp.parent.mkdir(exist_ok=True)
  if not vp.exists():
   if weights is None:v=np.asarray(main/scale,dtype=np.float32);valid=np.ones(len(main),bool)
   else:
    f=field(d,g,job,weights,primary);assert np.array_equal(f.cells,p['cells']);v=f.values;valid=np.isfinite(v).all(1)
    v[~valid]=main[~valid] # topology only; excluded from all agreement scores
   w=E.ward_hierarchy(v,p['cells'],d.H,d.W,cell_m=d.cell_m,bridge_mode='error' if job['scope']!='national' else 'nearest_largest')
   cuts=E.cut_children(w.children,len(v),ks);ag=[]
   for k in ks:lab=cuts[k].copy();lab[~valid]=-1;ag.append(match(mainlabels[k],lab))
   savez(vp,K=ks,agreement=np.stack(ag),valid=valid,binding=bound_text)
   print(json.dumps(dict(stage='diagnostic_complete',job=job,variant=name)),flush=True)
  vout=np.load(vp);assert str(vout['binding'])==bound_text;np.testing.assert_array_equal(vout['K'],ks)
  results.append(dict(variant=name,family=family,valid_cells=int(vout['valid'].sum()),agreement_mean=vout['agreement'].mean(1).tolist()))
 # Split-half profile repeatability at the common footprint.
 halves=[]
 for parity in [0,1]:
  hf=field(d,g,job,(bi%2==parity).astype(float),primary);hp={}
  for k,lab in mainlabels.items():
   available=np.isfinite(hf.values).all(1);mass=np.bincount(lab[available],minlength=k);hp[k]=np.full((k,main.shape[1]),np.nan)
   for axis in range(main.shape[1]):hp[k][:,axis]=np.divide(np.bincount(lab[available],weights=hf.values[available,axis],minlength=k),mass,out=np.full(k,np.nan),where=mass>0)
   savez(dest/'diagnostics'/f'half_{parity}_K{k:04d}.npz',profiles=hp[k],valid_cells_per_region=mass,binding=bound_text)
  halves.append(hp)
 split={}
 for k in ks:
  a,b=halves[0][k],halves[1][k];ok=np.isfinite(a).all(1)&np.isfinite(b).all(1);rr=np.full(k,np.nan)
  for r in np.flatnonzero(ok):
   if a[r].std()>0 and b[r].std()>0:rr[r]=np.corrcoef(a[r],b[r])[0,1]
  split[str(k)]={'finite_regions':int(np.isfinite(rr).sum()),'median_profile_r':float(np.nanmedian(rr)) if np.isfinite(rr).any() else None}
  import pandas as pd
  table=pd.read_parquet(dest/f'regions_K{k:04d}.parquet');table['split_half_raw_profile_r']=rr
  lab=mainlabels[k];nk=np.bincount(lab,minlength=k)
  for family in ['bootstrap','source_removal','source_reweight','coordinate_standardization']:
   members=[r for r in results if r['family']==family]
   per_cell=np.zeros(len(lab),float)
   for member in members:
    with np.load(dest/'diagnostics'/f"{member['variant']}.npz") as vr:per_cell+=vr['agreement'][ks.index(k)]
   per_cell/=len(members)
   regional=np.bincount(lab,weights=per_cell,minlength=k)/nk
   table['stability' if family=='bootstrap' else family+'_sensitivity']=regional if family=='bootstrap' else 1-regional
  table.to_parquet(dest/'diagnostics'/f'regions_K{k:04d}.parquet',index=False)
 savej(dest/'DIAGNOSTICS.json',dict(model=MODEL,job=job,binding=bound,K=ks,variants=results,split_half_raw_coordinate_correlation=split,split_half_note='Raw full-coordinate profile correlation; differs from prior z-score correlation. Per-region profiles retained for interpretation.',missing_holdout_cells='primary topology bridge only; no agreement credit',finished=time.time()))

def run():
 ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['primary','diagnostics','one']);ap.add_argument('--scope');ap.add_argument('--family',default='adaptive');ap.add_argument('--level',type=int);ap.add_argument('--diagnostic',action='store_true');args=ap.parse_args()
 assert (OUT/'READY.json').exists(),'Staging must complete first'
 todo=[dict(scope=args.scope,family=args.family,level=args.level)] if args.mode=='one' else jobs()
 for job in todo:
  if args.scope and job['scope']!=args.scope:continue
  (diagnostics if args.mode=='diagnostics' or args.diagnostic else mainfit)(job)
if __name__=='__main__':run()
