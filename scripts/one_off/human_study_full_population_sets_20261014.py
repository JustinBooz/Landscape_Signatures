#!/usr/bin/env python3
"""Bounded batched exchange search after the full-population role screen.
Scores are design diagnostics, not human effect size, power, or global optima.
"""
import os
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:os.environ[k]='4'
import json,time,argparse
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from human_study_full_population_20261014 import ROOT,OUT,DATA,NAT,save,sha
from human_study_whole_sets_10_20261013 import precision,incidence,information

class Search:
 def __init__(self):
  receipt=json.loads((OUT/'SCREEN_COMPLETE.json').read_text());assert receipt['complete']
  self.receipt=receipt;self.ids=np.load(DATA/'capture_id.npy');self.n=len(self.ids)
  old=json.loads((ROOT/'outputs/human_study_20261001/urban_revision_20261014/assets/ASSETS.json').read_text());self.old=old
  tr=[119,120,406,407];self.tr=tr
  def array(new,oldkey):return np.concatenate([np.load(DATA/(new+'.npy')),np.load(old['arrays'][oldkey+'.npy']['path'])[tr]])
  self.p=array('profiles','profiles').astype('float64');self.c=array('configuration64','configuration64').astype('float64')
  self.raw=array('environment_raw10','environment_raw10');self.xy=array('xy','site_xy')
  self.g=np.concatenate([np.load(DATA/'geographic8.npy'),np.load(ROOT/'outputs/human_study_20261001/urban_revision_20261014/assets/geographic_complete8.npy')[tr]])
  self.source=np.r_[np.load(DATA/'source.npy'),[3]*4];self.year=np.r_[np.load(DATA/'year.npy'),[2021,2026,2021,2026]].astype(float);self.year[self.year<=0]=np.nan
  rankpath=DATA/'search_environment_rank10.npy'
  if rankpath.exists():self.e=np.load(rankpath)
  else:
   env=np.load(NAT/'env10.npy',mmap_mode='r');b=np.load(NAT/'border.npz');eligible=b['inside']&(b['border_distance_m']>=1024)
   self.e=np.full(self.raw.shape,np.nan)
   for j in range(10):
    ref=np.sort(env[eligible&np.isfinite(env[:,j]),j]);v=self.raw[:,j];self.e[:,j]=(np.searchsorted(ref,v,'left')+np.searchsorted(ref,v,'right'))/(2*len(ref));self.e[~np.isfinite(v),j]=np.nan
   np.save(rankpath,self.e)
  self.pool=np.flatnonzero(np.isfinite(self.e[:self.n]).all(1)&np.isfinite(self.g[:self.n]).all(1))
  self.exclusions=[]
  for s in old['singles']:
   flags=s['flags'];reasons=[k for k in ('entire_capture_unusable','enclosed_interior','night_or_black','missing_photograph','rail_vehicle_visible') if flags.get(k)]
   if s['capture_id']==1007572:reasons.append('previous explicit enclosed-viaduct exclusion')
   if reasons:self.exclusions.append({'capture_id':s['capture_id'],'reasons':reasons})
  audit=OUT/'PHOTO_EXCLUSIONS.json'
  if audit.exists():self.exclusions+=json.loads(audit.read_text())['records']
  self.pool=self.pool[~np.isin(self.ids[self.pool],[r['capture_id'] for r in self.exclusions])]
  ex=json.loads((DATA/'EXTRA_NOMINATIONS.json').read_text());baseline=next(r['capture_ids'] for r in ex['records'] if r['kind']=='uniform_complete_environment_baseline');baseline=np.searchsorted(self.ids,baseline);baseline=baseline[np.isin(baseline,self.pool)]
  rng=np.random.default_rng(202610149);a=rng.choice(baseline,20000);b=rng.choice(baseline,20000);k=a!=b
  self.scale=self.dist(a[k],b[k]).std(0);assert (self.scale>0).all()
  self.weights={};self.geom={}
  for n in [8,10]:
   groups=list(range(6))+([6,6,7,7] if n==10 else [6,7]);i,j,_,_=incidence(groups)
   temporal=np.arange(n)>=6
   self.geom[n]=(i,j,(np.array(groups)[i]==np.array(groups)[j]).astype(float),(temporal[i]!=temporal[j]).astype(float))
   self.weights[n]=[precision(groups,r) for r in [0,.3,1]]
  self.fixed=np.arange(self.n,self.n+4);self.evaluated=0
  save(OUT/'SET_SEARCH_REGISTRATION.json',dict(screen_sha256=sha(OUT/'SCREEN_COMPLETE.json'),code_sha256=sha(__file__),pool=len(self.pool),eligible_missing_env_retained_in_screen_not_imputed=int((~np.isfinite(self.e[:self.n]).all(1)).sum()),minimum_separation_m=0,duplicate_coordinates_disallowed=True,fixed_temporal_places=['Hombrechtikon','Worben'],distance_scaling=self.scale.tolist(),scaling_reference='20,000 seeded random pairs drawn from 2,048 hash-uniform full-population complete-environment captures, nonself only; sampled scale estimate',environment_ranks='exact midranks among full eligible finite field values',search='All nominee substitutions, three starts per objective, maximum 12 improving exchanges; no national or candidate all-pairs matrix',objectives=['balanced','coverage subject to random-panel median balanced floor'],known_photo_exclusions=self.exclusions,limitations=['No claim of globally best set','Eight physical places cannot exhaust the national population','Cached geographic predictors require exact finalist verification','Photographs must be reviewed before recommendations']))
 def dist(self,a,b):
  full=np.square(self.p[a]-self.p[b]).sum(-1);cfg=np.square(self.c[a]-self.c[b]).sum(-1)
  return np.stack([np.sqrt(np.maximum(0,full-cfg)),np.sqrt(cfg),np.sqrt(np.square(self.e[a]-self.e[b]).mean(-1)),np.linalg.norm(self.g[a]-self.g[b],axis=-1)],axis=-1)
 def metric(self,states):
  states=np.asarray(states,int);rows=np.concatenate([states,np.broadcast_to(self.fixed,(len(states),4))],axis=1)
  # Edges are shared by many exchange proposals. Evaluate only unique queried edges.
  allpairs=[]
  for n in [10,8]:
   rr=rows if n==10 else rows[:,[0,1,2,3,4,5,7,9]];i,j,_,_=self.geom[n];allpairs.append(np.sort(np.stack([rr[:,i],rr[:,j]],axis=-1),axis=-1))
  combined=np.concatenate([a.reshape(-1,2) for a in allpairs]);pairs,inv=np.unique(combined,axis=0,return_inverse=True)
  dvals=np.empty((len(pairs),4))
  for start in range(0,len(pairs),4096):
   p=pairs[start:start+4096];dvals[start:start+4096]=self.dist(p[:,0],p[:,1])/self.scale
  balanced=np.full(len(states),np.inf);offset=0
  for n in [10,8]:
   rr=rows if n==10 else rows[:,[0,1,2,3,4,5,7,9]];i,j,within,mixed=self.geom[n];m=len(i);d=dvals[inv[offset:offset+len(states)*m]].reshape(len(states),m,4);offset+=len(states)*m
   years=self.year[rr];miss=~np.isfinite(years[:,i])|~np.isfinite(years[:,j])
   q=np.stack([np.ones((len(states),m)),np.broadcast_to(within,(len(states),m)),np.broadcast_to(mixed,(len(states),m)),(self.source[rr[:,i]]!=self.source[rr[:,j]]).astype(float),np.where(miss,0,abs(years[:,i]-years[:,j])/10),miss.astype(float)],axis=-1)
   for w in self.weights[n]:
    dq=np.swapaxes(d,1,2)@w@q;h=(np.swapaxes(d,1,2)@w@d-dq@np.linalg.pinv(np.swapaxes(q,1,2)@w@q,rcond=1e-10)@np.swapaxes(dq,1,2))/m
    balanced=np.minimum(balanced,np.maximum(0,np.linalg.eigvalsh((h+np.swapaxes(h,1,2))/2)[:,0]))
  core=rows[:,[0,1,2,3,4,5,7,9]];coverage=np.ptp(self.e[core],axis=1).mean(1)
  # Reject identity/coordinate duplication, without an arbitrary separation threshold.
  i,j=np.triu_indices(8,1);valid=(np.linalg.norm(self.xy[core[:,i]]-self.xy[core[:,j]],axis=-1)>0).all(1)
  self.evaluated+=len(states);return np.where(valid,balanced,-np.inf),coverage
 def optimize(self,state,objective,floor,tag):
  state=np.array(state);history=[]
  for it in range(12):
   if hasattr(self,'prepare_distances'):self.prepare_distances(state)
   base,bcov=self.metric([state]);value=base[0] if objective=='balanced' else (bcov[0] if base[0]>=floor else -np.inf);best=state.copy()
   for slot in range(6):
    for start in range(0,len(self.pool),512):
     ids=self.pool[start:start+512];ss=np.tile(state,(len(ids),1));ss[:,slot]=ids;b,c=self.metric(ss);v=b if objective=='balanced' else np.where(b>=floor,c,-np.inf);k=np.argmax(v)
     if v[k]>value+1e-10:value=float(v[k]);best=ss[k].copy()
   b,c=self.metric([best]);history.append(dict(iteration=it,balanced=float(b[0]),coverage=float(c[0]),single_capture_ids=self.ids[best].tolist()))
   save(OUT/(tag+'.json'),dict(stage='numerical_proposal_not_photo_reviewed',objective=objective,history=history,screen_sha256=sha(OUT/'SCREEN_COMPLETE.json'),evaluated=self.evaluated))
   print(tag,it,b[0],c[0],flush=True)
   if np.array_equal(best,state):break
   state=best
  return history[-1]

def main():
 s=Search();rng=np.random.default_rng(20261014);states=np.array([rng.choice(s.pool,6,replace=False) for _ in range(512)]);b,c=s.metric(states);floor=float(np.median(b[np.isfinite(b)]));save(OUT/'RANDOM_CALIBRATION.json',dict(count=len(states),balanced=b.tolist(),coverage=c.tolist(),balanced_floor=floor))
 original=np.searchsorted(s.ids,[20016,36842,84876,125063,151455,263116]);starts=[original,states[np.argmax(b)],states[np.argmax(np.where(b>=floor,c,-np.inf))]]
 proposals=[]
 for obj in ['balanced','coverage']:
  for k,st in enumerate(starts):proposals.append(dict(objective=obj,**s.optimize(st,obj,floor,f'{obj}_{k}')))
 save(OUT/'NUMERICAL_SET_PROPOSALS.json',dict(complete=True,ready_for_recommendation=False,proposals=proposals,evaluated=s.evaluated,temporal_pairs_preserved=True,required_next=['exact finalist metadata and geographic verification','exact photographic review','source/support and nomination-depth sensitivity','whole-set panoramas']))
if __name__=='__main__':
 with threadpool_limits(4):main()
