#!/usr/bin/env python3
"""Exact complete-set exchange scores with safe Rayleigh upper bounds.

The bound can discard an exchange only when it cannot beat the retained score.
It does not subsample the population. Small nuisance matrices depend on source
and year, so reuse them within those groups instead of inverting per capture.
"""
import numpy as np
from human_study_whole_sets_10_20261013 import incidence, precision, information

RATIOS = (0., .3, 1.)

def nuisance(source, years, groups):
    i, j, _, _ = incidence(groups)
    missing = ~np.isfinite(years[i]) | ~np.isfinite(years[j])
    temporal = np.arange(len(groups)) >= 6
    return np.column_stack((np.ones(len(i)), np.asarray(groups)[i] == np.asarray(groups)[j],
        temporal[i] != temporal[j], source[i] != source[j],
        np.where(missing, 0., np.abs(years[i]-years[j])/10), missing))

def direct(distances, source, years):
    """Scalar reference calculation, no exchange algebra or pruning."""
    score = np.inf
    for nodes in (np.arange(10), np.array([0,1,2,3,4,5,7,9])):
        n = len(nodes); groups = list(range(6)) + ([6,6,7,7] if n == 10 else [6,7])
        i,j,_,_ = incidence(groups); d = distances[nodes[i], nodes[j]]
        q = nuisance(source[nodes], years[nodes], groups)
        for ratio in RATIOS:
            h = information(d, q, precision(groups, ratio))
            score = min(score, max(0., np.linalg.eigvalsh(h)[0]))
    return score

class ExchangeMetric:
    def __init__(self, distances, source, years):
        self.distances = np.asarray(distances, float)
        self.source = np.asarray(source); self.years = np.asarray(years, float)
        self.cache = {}
        self.scenarios = []
        for nodes in (np.arange(10), np.array([0,1,2,3,4,5,7,9])):
            n = len(nodes); groups = list(range(6)) + ([6,6,7,7] if n == 10 else [6,7])
            i,j,_,_ = incidence(groups); d = self.distances[nodes[i],nodes[j]]
            q = nuisance(self.source[nodes], self.years[nodes], groups)
            for ratio in RATIOS:
                w = precision(groups, ratio); h = information(d,q,w)
                vals, vectors = np.linalg.eigh(h)
                self.scenarios.append(dict(nodes=nodes, groups=groups, i=i, j=j, d=d, w=w,
                    value=float(vals[0]), vector=vectors[:,0]))
        self.scenarios.sort(key=lambda x:x['value'])
        self.base = max(0., min(x['value'] for x in self.scenarios))

    def constants(self, slot, source, year, scenario):
        # -1 is the stored missing-year marker; real years are positive.
        key = (slot, int(source), int(year), scenario)
        if key in self.cache: return self.cache[key]
        s = self.scenarios[scenario]; nodes=s['nodes']; i=s['i']; j=s['j']; d=s['d']; w=s['w']
        src=self.source[nodes].copy(); yrs=self.years[nodes].copy()
        src[slot]=source; yrs[slot]=year if year>0 else np.nan
        q=nuisance(src,yrs,s['groups']); wq=w@q
        r=w-wq@np.linalg.pinv(q.T@wq,rcond=1e-10)@wq.T
        r=(r+r.T)*.5/len(i)
        edges=np.flatnonzero((i==slot)|(j==slot)); other=nodes[np.where(i[edges]==slot,j[edges],i[edges])]
        a=d.T@r@d; b=r[edges]@d; c=r[np.ix_(edges,edges)]
        value=(other,d[edges],a,b,c,s['vector'])
        self.cache[key]=value; return value

    def score(self, candidate_distances, source, year, slot, floor=-np.inf, prune=True):
        """Return exact values above floor; safely rejected rows get -inf.

        Distances are already divided by the frozen four-column scales.
        Floor is an incumbent or the Kth retained exchange, never a top-k
        nomination cutoff. A 1e-9 guard prevents floating-point close-call loss.
        """
        n=len(source); scores=np.full(n,np.inf); alive=np.ones(n,bool)
        years=np.where(np.isfinite(year)&(year>0),year,-1).astype(int)
        keys=np.column_stack((source,years)); unique, inverse=np.unique(keys,axis=0,return_inverse=True)
        for group,(src,yr) in enumerate(unique):
            members=np.flatnonzero(inverse==group)
            for scenario in range(len(self.scenarios)):
                ix=members[alive[members]]
                if not len(ix):break
                other,old,a,b,c,u=self.constants(slot,src,yr,scenario)
                delta=candidate_distances[ix][:,other,:]-old[None,:,:]
                if prune and np.isfinite(floor):
                    z=delta@u
                    upper=u@a@u+2*z@(b@u)+np.einsum('bi,ij,bj->b',z,c,z,optimize=True)
                    keep=upper>=floor-1e-9
                    alive[ix[~keep]]=False; scores[ix[~keep]]=-np.inf
                    ix=ix[keep]; delta=delta[keep]
                if not len(ix):continue
                linear=np.einsum('bik,ij->bkj',delta,b,optimize=True)
                h=a[None,:,:]+linear+linear.transpose(0,2,1)+np.einsum('bik,ij,bjl->bkl',delta,c,delta,optimize=True)
                value=np.maximum(0.,np.linalg.eigvalsh((h+h.transpose(0,2,1))*.5)[:,0])
                scores[ix]=np.minimum(scores[ix],value)
                if prune and np.isfinite(floor):
                    rejected=ix[scores[ix]<floor-1e-9]; alive[rejected]=False; scores[rejected]=-np.inf
        return scores

def test():
    import time
    rng=np.random.default_rng(202610145)
    vectors=[rng.normal(size=(522,k)) for k in (24,7,10,8)]
    scales=np.array([5.,3.,1.,3.])
    def distance(a,b):return np.stack([np.linalg.norm(v[a]-v[b],axis=-1)/sc for v,sc in zip(vectors,scales)],axis=-1)
    anchors=np.arange(10); d=distance(anchors[:,None],anchors[None,:])
    src=rng.integers(0,4,522); year=rng.choice([2010.,2021.,2026.,np.nan],522)
    engine=ExchangeMetric(d,src[:10],year[:10]); cand=np.arange(10,522)
    cd=distance(cand[:,None],anchors[None,:]); start=time.monotonic(); maximum=0.
    for slot in range(6):
        exact=engine.score(cd,src[cand],year[cand],slot,prune=False)
        for row in range(12):
            dd=d.copy(); dd[slot]=cd[row];dd[:,slot]=cd[row];dd[slot,slot]=0
            ss=src[:10].copy();ss[slot]=src[cand[row]];yy=year[:10].copy();yy[slot]=year[cand[row]]
            ref=direct(dd,ss,yy);maximum=max(maximum,abs(ref-exact[row]))
            np.testing.assert_allclose(exact[row],ref,rtol=2e-8,atol=2e-10)
        floor=float(np.quantile(exact,.8));bounded=engine.score(cd,src[cand],year[cand],slot,floor=floor)
        assert np.isfinite(bounded[exact>floor+1e-8]).all()
        np.testing.assert_allclose(bounded[np.isfinite(bounded)],exact[np.isfinite(bounded)],rtol=2e-8,atol=2e-10)
    return dict(passed=True,checks=['72 independent scalar exchange scores across all six slots','source/year/missing-year nuisance cases','3072 safe-pruning parity comparisons'],max_error=maximum,seconds=time.monotonic()-start)

if __name__=='__main__':
    import json
    from threadpoolctl import threadpool_limits
    with threadpool_limits(2):print(json.dumps(test()),flush=True)
