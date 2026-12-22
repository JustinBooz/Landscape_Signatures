import sys
sys.path.insert(0,'scripts/one_off')
import numpy as np
from human_study_full_population_sets_20261014 import Search
from human_study_whole_sets_10_20261013 import precision,incidence,information
s=Search.__new__(Search);rng=np.random.default_rng(782);s.n=20;s.p=rng.normal(size=(24,2112));s.c=s.p[:,-64:];s.e=rng.uniform(size=(24,10));s.g=rng.normal(size=(24,8));s.xy=rng.normal(size=(24,2));s.source=rng.integers(0,4,24);s.year=rng.integers(2010,2026,24).astype(float);s.year[3]=np.nan;s.scale=np.ones(4);s.fixed=np.arange(20,24);s.geom={};s.weights={};s.evaluated=0
for n in [8,10]:
 groups=list(range(6))+([6,6,7,7] if n==10 else [6,7]);i,j,_,_=incidence(groups);t=np.arange(n)>=6;s.geom[n]=(i,j,(np.array(groups)[i]==np.array(groups)[j]).astype(float),(t[i]!=t[j]).astype(float));s.weights[n]=[precision(groups,r) for r in [0,.3,1]]
states=np.array([rng.choice(20,6,replace=False) for _ in range(11)]);b,c=s.metric(states)
for k,state in enumerate(states):
 rows=np.r_[state,s.fixed];vals=[]
 for n in [10,8]:
  rr=rows if n==10 else rows[[0,1,2,3,4,5,7,9]];i,j,w,m=s.geom[n];d=s.dist(rr[i],rr[j]);year=s.year[rr];miss=~np.isfinite(year[i])|~np.isfinite(year[j]);q=np.stack([np.ones(len(i)),w,m,s.source[rr[i]]!=s.source[rr[j]],np.where(miss,0,abs(year[i]-year[j])/10),miss],axis=1)
  for weight in s.weights[n]:vals.append(max(0,np.linalg.eigvalsh(information(d,q,weight))[0]))
 assert np.allclose(b[k],min(vals),atol=1e-10)
 assert np.allclose(c[k],np.ptp(s.e[rows[[0,1,2,3,4,5,7,9]]],axis=0).mean())
print('11 batched designs agree with scalar reference across six covariance scenarios; missing-year nuisance included')
