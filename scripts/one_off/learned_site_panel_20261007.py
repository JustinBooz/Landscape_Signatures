"""Joint experimental-panel proposal from frozen learned profiles, not human-response fitting."""
import os
os.environ['OPENBLAS_NUM_THREADS']='4';os.environ['OMP_NUM_THREADS']='4'
import json,hashlib,time,math,html,re,csv
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/human_study_20261001/learned_comparative_sites_20261007'
ATLAS=ROOT/'graph_pipeline/outputs_v2_vitl_sparse_atom_gram_20260925/field_location_neighborhood_atlas_20261001'
def write(name,obj):
 p=OUT/name;t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(obj,indent=2,allow_nan=False));t.replace(p)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def clean(v):
 if isinstance(v,dict):return {k:clean(x) for k,x in v.items()}
 if isinstance(v,list):return [clean(x) for x in v]
 if isinstance(v,np.generic):return clean(v.item())
 if isinstance(v,float) and not math.isfinite(v):return None
 return v
def dist(a,ii,jj):
 # One source row at a time; condensed relation table, never an N x N matrix.
 norms=(a*a).sum(1);out=np.empty(len(ii));pos=0
 for i in range(len(a)-1):
  n=len(a)-i-1;out[pos:pos+n]=np.sqrt(np.maximum(0,norms[i]+norms[i+1:]-2*a[i+1:]@a[i]));pos+=n
 return out
def pidx(i,j,N):
 lo=np.minimum(i,j);hi=np.maximum(i,j)
 return np.clip(lo*(2*N-lo-1)//2+hi-lo-1,0,N*(N-1)//2-1)
def covariance_score(X,ridge):
 if X.ndim==2:X=X[None]
 means=X.mean(1);cov=np.einsum('bnd,bne->bde',X,X)/X.shape[1]-means[:,:,None]*means[:,None,:]
 return np.linalg.slogdet(cov+ridge*np.eye(X.shape[-1]))[1]
def score(S,X,N,ridge,coverage=4):
 i,j=np.triu_indices(len(S),1);ind=pidx(np.array(S)[i],np.array(S)[j],N)
 return float(covariance_score(X[ind],ridge)[0]-coverage*np.sum((PAIR_BINS[ind,:X.shape[1]*3].mean(0)-1/3)**2))
def optimize(X,groups,xy,ridge=.05,spacing=0,starts=5,coverage=4):
 N=len(groups);d=X.shape[1];rng=np.random.default_rng(20261007);allc=np.arange(N);best=None;traces=[]
 def allowed(c,S):
  return (c not in EXCLUDED and (not S or (not np.isin(groups[c],groups[S]).any() and np.linalg.norm(xy[S]-xy[c],axis=1).min()>=spacing)))
 def proposals(S,slot):
  rest=np.delete(np.array(S),slot);i,j=np.triu_indices(len(rest),1);base=X[pidx(rest[i],rest[j],N)]
  edges=X[pidx(allc[:,None],rest[None,:],N)];s=base.sum(0)+edges.sum(1)
  cross=base.T@base+np.einsum('cnd,cne->cde',edges,edges);m=153
  cv=cross/m-s[:,:,None]*s[:,None,:]/m**2
  vals=np.linalg.slogdet(cv+ridge*np.eye(d))[1]
  basebins=PAIR_BINS[pidx(rest[i],rest[j],N),:d*3].sum(0)
  edgebins=PAIR_BINS[pidx(allc[:,None],rest[None,:],N),:d*3].sum(1)
  vals-=coverage*np.sum(((basebins+edgebins)/m-1/3)**2,axis=1)
  bad=np.isin(groups,groups[rest]);bad|=np.isin(allc,rest);bad|=np.isin(allc,list(EXCLUDED))
  if spacing:bad|=(np.linalg.norm(xy[:,None]-xy[rest][None],axis=2)<spacing).any(1)
  vals[bad]=-np.inf;return vals
 for start in range(starts):
  S=[]
  for c in rng.permutation(N):
   if allowed(c,S):S.append(int(c))
   if len(S)==18:break
  assert len(S)==18
  tr=[score(S,X,N,ridge,coverage)]
  for sweep in range(25):
   changed=False
   for slot in rng.permutation(18):
    vals=proposals(S,slot);k=int(np.argmax(vals))
    if vals[k]>score(S,X,N,ridge,coverage)+1e-9:S[slot]=k;changed=True
   value=score(S,X,N,ridge,coverage);assert value>=tr[-1]-1e-8;tr.append(value)
   if not changed:break
  traces.append(dict(start=start,trace=tr,converged_single_swaps=not changed))
  if best is None or tr[-1]>best[0]:best=(tr[-1],S)
 # Make the record invariant to arbitrary slot order; each replacement evaluates the whole collection.
 S=sorted(best[1]);replacements=[]
 for slot in range(18):
  vals=proposals(S,slot);vals[S[slot]]=-np.inf
  replacements.append([dict(index=int(k),score=float(vals[k]),score_change=float(vals[k]-best[0])) for k in np.argsort(vals)[-3:][::-1] if np.isfinite(vals[k])])
 return dict(selected=S,score=best[0],starts=starts,traces=traces,replacements=replacements)
def main():
 global PAIR_BINS,EXCLUDED
 if (OUT/'WITHDRAWN.json').exists():
  raise SystemExit('WITHDRAWN: premature atlas-based selector. Do not rerun; site selection follows the completed model release.')
 start=time.time();rec=json.loads((OUT/'candidate_scoring_receipt.json').read_text());assert rec['state']=='complete'
 method=json.loads((OUT/'proposed_design.json').read_text())
 locs=json.loads((OUT/'candidates.json').read_text());meta=json.loads((OUT/'observed_metadata.json').read_text())
 theta=np.load(OUT/'visual_theta.npy');valid=np.isfinite(theta).all(1);ix=np.flatnonzero(valid);loc=[locs[i] for i in ix];mt=[meta[i] for i in ix];theta=theta[ix];N=len(ix);H=rec['H']
 review=json.loads((OUT/'photographic_review.json').read_text())['reviewed_site_flags'];EXCLUDED={i for i,l in enumerate(loc) if review.get(l['site_id'],{}).get('exclude_primary')}
 xy=np.array([[r['easting'],r['northing']] for r in loc]);groups=np.array([r['group_id'] for r in mt]);ii,jj=np.triu_indices(N,1)
 gram=np.load(OUT/'configuration_gram.npy');ev,U=np.linalg.eigh(gram);assert ev.min()>-1e-10
 T=U@np.diag(np.sqrt(np.maximum(ev,0)))
 def field(a):return np.c_[a[:,:H],a[:,H:]@T]
 C=dist(theta[:,:H],ii,jj);Q=dist(theta[:,H:]@T,ii,jj)
 source=[r['source'] for r in loc];sourcepairs=np.array(['|'.join(sorted([source[i],source[j]])) for i,j in zip(ii,jj)])
 levels=sorted(set(sourcepairs));dates=[(r.get('dates')or [''])[0] for r in loc]
 years=np.array([int(x[:4]) if re.match(r'^\d{4}-',x) else np.nan for x in dates]);months=np.array([int(x[5:7]) if re.match(r'^\d{4}-\d{2}',x) else np.nan for x in dates])
 yr=np.abs(years[ii]-years[jj]);mo=1-np.cos(2*np.pi*(months[ii]-months[jj])/12)
 spatial=np.linalg.norm(xy[ii]-xy[jj],axis=1);cells=np.load(OUT/'observed_cells.npy')[ix]
 mask=np.empty(len(ii));pos=0
 for i in range(N-1):
  n=N-i-1;mask[pos:pos+n]=np.abs(cells[i+1:]-cells[i]).sum(1);pos+=n
 nuisance=np.column_stack([np.ones(len(ii)),*[sourcepairs==l for l in levels[1:]],np.nan_to_num(yr)/10,np.nan_to_num(mo),~np.isfinite(yr),~np.isfinite(mo),mask,np.log1p(spatial/1000)])
 def descriptors(L):
  G=dist(field(np.load(OUT/f'geographic_reference_{L}.npy')[ix]),ii,jj)
  D=dist(field(np.load(OUT/f'departure_{L}.npy')[ix]),ii,jj)
  raw=np.c_[C,Q,G,D];ranks=np.column_stack([rankdata(raw[:,k],method='average')/(len(raw)+1) for k in range(4)])
  coef=np.linalg.lstsq(nuisance,ranks,rcond=None)[0];res=ranks-nuisance@coef;sd=res.std(0);assert (sd>1e-6).all()
  return raw,ranks,res/sd,dict(nuisance_rank=int(np.linalg.matrix_rank(nuisance)),residual_sd=sd.tolist(),fraction_variance_after_nuisance=(sd**2/ranks.var(0)).tolist(),coefficient=coef.tolist())
 primary=None;variants={}
 for L in [2048,4096,8192]:
  raw,ranks,X,nuis=descriptors(L);PAIR_BINS=np.column_stack([((ranks[:,k]*3).astype(int)==b) for k in range(4) for b in range(3)]).astype(np.int16);run=optimize(X,groups,xy)
  variants[str(L)]=dict(selected=run['selected'],site_ids=[loc[i]['site_id'] for i in run['selected']],score=run['score'])
  if L==2048:primary=(run,raw,ranks,X,nuis)
  print('selected scale',L,'elapsed',time.time()-start,flush=True)
 run,raw,ranks,X,nuis=primary;S=run['selected'];PAIR_BINS=np.column_stack([((ranks[:,k]*3).astype(int)==b) for k in range(4) for b in range(3)]).astype(np.int16)
 for name,xx,ridge,spacing,coverage in [('visual_only',X[:,:2],.05,0,4),('ridge_001',X,.01,0,4),('ridge_02',X,.2,0,4),('spacing_5km',X,.05,5000,4),('coverage_0',X,.05,0,0),('coverage_2',X,.05,0,2),('coverage_8',X,.05,0,8)]:
  z=optimize(xx,groups,xy,ridge=ridge,spacing=spacing,starts=3,coverage=coverage);variants[name]=dict(selected=z['selected'],site_ids=[loc[i]['site_id'] for i in z['selected']],score=z['score'])
  print('selected variant',name,'elapsed',time.time()-start,flush=True)
 si,sj=np.triu_indices(18,1);pid=pidx(np.array(S)[si],np.array(S)[sj],N)
 def metrics(indices):
  a,b=np.triu_indices(len(indices),1);ind=pidx(np.array(indices)[a],np.array(indices)[b],N);R=ranks[ind];xx=X[ind]
  cov=np.cov(xx,rowvar=False,bias=True);ve=np.linalg.eigvalsh(cov)
  rest=np.c_[np.ones(len(xx)),xx[:,[0,1,3]]];res=xx[:,2]-rest@np.linalg.lstsq(rest,xx[:,2],rcond=None)[0]
  return dict(descriptor_order=['content','configuration','geographic','departure'],adjusted_covariance_eigenvalues=ve.tolist(),condition_number=float(ve[-1]/max(ve[0],1e-12)),geographic_remaining_variance_after_other_descriptors=float(res.var()),rank_bin_counts={name:np.bincount(np.minimum((R[:,k]*3).astype(int),2),minlength=3).tolist() for k,name in enumerate(['content','configuration','geographic','departure'])},all_descriptors_intermediate=int(((R>1/3)&(R<2/3)).all(1).sum()),all_descriptors_near=int((R<1/3).all(1).sum()),all_descriptors_far=int((R>2/3).all(1).sum()),known_groups=len(set(groups[indices])),min_separation_m=float(spatial[ind].min()),same_source_pairs=int((np.array(source)[np.array(indices)[a]]==np.array(source)[np.array(indices)[b]]).sum()),sources={s:int(sum(source[i]==s for i in indices)) for s in sorted(set(source))})
 for v in variants.values():
  v['overlap_with_primary']=len(set(S)&set(v['selected']));v['evaluated_under_primary']=score(v['selected'],X,N,.05);v['metrics_under_primary']=metrics(v['selected'])
 rng=np.random.default_rng(8831);bench=[]
 for k in range(256):
  ss=[]
  for v in rng.permutation(N):
   if v not in EXCLUDED and groups[v] not in groups[ss]:ss.append(int(v))
   if len(ss)==18:break
  bench.append(score(ss,X,N,.05))
 rows=[]
 for a,b,k in zip(si,sj,pid):
  r=ranks[k];roles=[]
  if r[0]<1/3 and r[1]>2/3:roles.append('similar content / different configuration')
  if r[2]<1/3 and max(r[0],r[1])>2/3:roles.append('similar geographic profile / different observed scene')
  if max(r[0],r[1])<1/3 and r[2]>2/3:roles.append('similar observed scene / different geographic profile')
  if ((r>1/3)&(r<2/3)).all():roles.append('intermediate relationship')
  if (r<1/3).all():roles.append('ordinary agreement / similar')
  if (r>2/3).all():roles.append('ordinary agreement / different')
  rows.append(dict(site_a=loc[S[a]]['site_id'],site_b=loc[S[b]]['site_id'],municipality_a=loc[S[a]].get('municipality'),municipality_b=loc[S[b]].get('municipality'),content_percentile=float(r[0]),configuration_percentile=float(r[1]),geographic_percentile=float(r[2]),departure_percentile=float(r[3]),separation_m=float(spatial[k]),source_pair=sourcepairs[k],year_gap=clean(yr[k]),relationship='; '.join(roles) or 'mixed measured relationship',interpretation='relative to candidate-pool pairs; descriptive thirds, not scientific eligibility thresholds'))
 panel=[]
 for slot,i in enumerate(S):
  l=loc[i];page=ATLAS/'sites'/f"{l['site_id']}.html";images=[]
  if page.exists():
   images=[str((page.parent/html.unescape(p)).resolve()) for p in re.findall(r'<img[^>]+src=[\"\']([^\"\']+)',page.read_text()) if '.jpg' in p.lower()]
  pairs=[r for r in rows if l['site_id'] in [r['site_a'],r['site_b']]]
  roles=sorted(set(r['relationship'] for r in pairs if r['relationship']!='mixed measured relationship'))
  replacement=[dict(site_id=loc[z['index']]['site_id'],municipality=loc[z['index']].get('municipality'),easting=loc[z['index']]['easting'],northing=loc[z['index']]['northing'],lat=loc[z['index']]['lat'],lon=loc[z['index']]['lon'],score_change=z['score_change']) for z in run['replacements'][slot]]
  panel.append(dict(number=slot+1,**l,known_group=int(groups[i]),identity_stratum=int(mt[i]['identity_stratum']),capture_track=int(mt[i]['capture_track']),observed_views=int(np.load(OUT/'scored_view_counts.npy')[ix[i]]),site_page=str(page),images=images,roles=roles or ['multivariate comparison support; no named contrast under descriptive thirds'],replacements=replacement,stability_in_variants={name:l['site_id'] in v['site_ids'] for name,v in variants.items()},photo_review='pending'))
 np.savez(OUT/'condensed_pair_descriptors.npz',candidate_original_index=ix,pair_i=ii,pair_j=jj,raw=raw,percentiles=ranks,nuisance_adjusted=X)
 receipt=clean(dict(status='PROPOSED experimental panel; no participant data, not a validated optimum; photographic/field review pending',design=method,design_sha256=sha(OUT/'proposed_design.json'),scoring_receipt_sha256=sha(OUT/'candidate_scoring_receipt.json'),code_sha256=sha(__file__),candidate_count=N,photographic_exclusions=review,eligible_count=N-len(EXCLUDED),selected_count=18,optimizer=run,metrics=metrics(S),nuisance=nuis,variants=variants,random_panel_benchmark=dict(count=256,quantiles=np.quantile(bench,[0,.25,.5,.75,1]).tolist(),primary_score=run['score'],meaning='geometric design diagnostic; not a significance test or power calculation'),seconds=time.time()-start,sites=panel))
 write('panel_proposal.json',receipt);write('comparison_table.json',rows)
 with open(OUT/'comparison_table.csv','w') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 fields=['number','site_id','municipality','source','lat','lon','easting','northing','observed_views','known_group','identity_stratum','photo_review','field_access']
 with open(OUT/'proposed_18_sites.csv','w') as f:
  w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows({k:r.get(k) for k in fields} for r in panel)
 print(json.dumps(dict(metrics=receipt['metrics'],variants={k:dict(overlap=v['overlap_with_primary'],score=v['evaluated_under_primary']) for k,v in variants.items()},sites=[(x['number'],x['municipality'],x['site_id']) for x in panel]),indent=2),flush=True)
if __name__=='__main__':main()
