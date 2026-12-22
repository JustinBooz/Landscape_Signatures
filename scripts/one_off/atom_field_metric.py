#!/usr/bin/env python3
"""Pairwise observed-support distance for atom-field image summaries."""
import numpy as np

GROUP_WEIGHTS=dict(mean=1.0,variance=.5,spatial=1.0,cooccurrence=.5)
MIN_MEAN=8
MIN_VARIANCE=16
MIN_BIN=4


def compare(a,b,scale=None):
    """Return distance and uncertainty, never replacing missing observations by 0.

    a,b contain mean, variance, bins[4,D], bin_support[4], support and
    optional cooccurrence. scale maps group name to positive feature SDs.
    The caller must keep population generation and scaling receipts.
    """
    n,m=int(a['support']),int(b['support'])
    if min(n,m)<MIN_MEAN:
        return dict(comparable=False,reason='global observed support below 8')
    if scale is None:scale={}
    terms=[];variance=[];used=[]
    def add(name,x,y,weight,ni,nj,vx=None,vy=None):
        x=np.asarray(x,np.float64);y=np.asarray(y,np.float64)
        s=np.asarray(scale.get(name,1.),np.float64)
        assert np.isfinite(x).all() and np.isfinite(y).all() and np.all(s>0)
        terms.append(weight*float(np.mean(((x-y)/s)**2)))
        if vx is not None and vy is not None:
            vx=np.asarray(vx,np.float64);vy=np.asarray(vy,np.float64)
            variance.append(weight*float(np.mean((vx/ni+vy/nj)/(s*s))))
        used.append(name)
    add('mean',a['mean'],b['mean'],GROUP_WEIGHTS['mean'],n,m,
        a['variance'],b['variance'])
    if min(n,m)>=MIN_VARIANCE:
        add('variance',a['variance'],b['variance'],GROUP_WEIGHTS['variance'],n,m)
    common=[]
    for j in range(4):
        ni,nj=int(a['bin_support'][j]),int(b['bin_support'][j])
        if min(ni,nj)<MIN_BIN:continue
        common.append(j)
    for j in common:
        add('spatial',a['bins'][j],b['bins'][j],
            GROUP_WEIGHTS['spatial']/len(common),
            int(a['bin_support'][j]),int(b['bin_support'][j]),
            a['variance'],b['variance'])
    if 'cooccurrence' in a and 'cooccurrence' in b:
        add('cooccurrence',a['cooccurrence'],b['cooccurrence'],
            GROUP_WEIGHTS['cooccurrence'],n,m)
    weight=(GROUP_WEIGHTS['mean']+
        (GROUP_WEIGHTS['variance'] if 'variance' in used else 0)+
        (GROUP_WEIGHTS['spatial'] if common else 0)+
        (GROUP_WEIGHTS['cooccurrence'] if 'cooccurrence' in used else 0))
    squared=sum(terms)/weight
    nominal_uncertainty=np.sqrt(sum(variance)/weight)
    return dict(comparable=True,distance=float(np.sqrt(max(squared,0))),
        nominal_uncertainty=float(nominal_uncertainty),
        common_spatial_bins=common,groups=used,
        support_a=n,support_b=m,weight=float(weight))


def battery():
    a=dict(support=64,mean=np.array([1.,2.]),variance=np.array([.2,.2]),
           bins=np.array([[1.,2.]]*4),bin_support=np.array([16]*4),
           cooccurrence=np.array([.2,.4]))
    b=dict(support=12,mean=np.array([1.,3.]),variance=np.array([.4,.4]),
           bins=np.array([[2.,2.],[np.nan,np.nan],[np.nan,np.nan],[np.nan,np.nan]]),
           bin_support=np.array([5,3,2,2]),cooccurrence=np.array([.2,.5]))
    x=compare(a,b)
    assert x['comparable'] and x['common_spatial_bins']==[0]
    assert x['nominal_uncertainty']>0 and x['distance']>0
    assert not compare(a,b|{'support':7})['comparable']
    c=compare(a,a)
    assert c['distance']==0 and c['common_spatial_bins']==[0,1,2,3]
    print('atom-field metric battery PASS 4')

if __name__=='__main__':battery()
