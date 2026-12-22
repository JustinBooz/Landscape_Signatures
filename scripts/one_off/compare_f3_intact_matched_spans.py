#!/usr/bin/env python3
"""Stream same-photo F3 span coverage and covariance-weighted overlap."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
GP=ROOT/'graph_pipeline'
NEW=GP/'outputs_v2_vitl_regionfirst_f3_intact_20260925'
OLD=GP/'outputs_v2_vitl_iso/f3_landscape_anchor_20260924/iso'
T05=GP/'outputs_v2_vitl_iso/f3_landscape_content_t05_n05_20260924/iso'
OUT=NEW/'matched_span_comparison'
SPEC=ROOT/'v2/f3_intact_matched_span_comparison_20260925.md'
KS=(8,16,32)


def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()


def rank_cos(cov_a,cov_b,cross):
    def invroot(c):
        w,v=np.linalg.eigh(c)
        assert np.min(w)>0
        return (v/np.sqrt(w))@v.T
    s=np.linalg.svd(invroot(cov_a)@cross@invroot(cov_b),compute_uv=False)
    return np.clip(s,0,1)


def battery():
    a=np.array([[1.,0.],[0.,2.]])
    b=np.array([[0.,1.],[2.,0.]])
    got=rank_cos(a.T@a,b.T@b,a.T@b)
    assert np.allclose(got,[1,1],atol=1e-12)
    q,_=np.linalg.qr(np.array([[1.,0.],[0.,1.],[0.,0.]]))
    assert q.shape==(3,2)
    OUT.mkdir(exist_ok=True)
    (OUT/'battery.json').write_text(json.dumps(dict(complete=True,checks=2,
        inputs={str(p):sha(p) for p in (SPEC,Path(__file__))}),indent=2)+'\n')
    print('matched F3 span battery PASS 2')


def main():
    b=json.loads((OUT/'battery.json').read_text())
    assert b['complete'] and b['inputs']=={str(p):sha(p) for p in (SPEC,Path(__file__))}
    fit=json.loads((NEW/'iso/complete.json').read_text())
    assert fit['complete'] and fit['prepared_sha256']==sha(NEW/'prepared.json')
    if (OUT/'complete.json').exists():
        r=json.loads((OUT/'complete.json').read_text())
        assert r['complete'] and r['inputs'][str(NEW/'iso/complete.json')]==sha(NEW/'iso/complete.json')
        print('matched F3 span checkpoint verified');return
    paths=dict(new=NEW/'iso',old=OLD,t05=T05)
    q={};reported={}
    for name,path in paths.items():
        with np.load(path/'iso_axes.npz') as z:
            basis=np.asarray(z['basis'],np.float64)
        report=json.loads((path/'discovery_report.json').read_text())
        assert basis.shape[0]==1024 and basis.shape[1]>=max(KS)
        reported[name]=int(report['K'])
        q[name],_=np.linalg.qr(basis[:,:max(KS)],mode='reduced')
    mask=np.load(NEW/'eligible.npy')
    pos=np.flatnonzero(mask)
    assert len(pos)==627521
    x=np.load(NEW/'iso.npy',mmap_mode='r')
    assert len(x)==len(mask) and x.shape[1]==1024
    n=len(pos);sum_x=np.zeros(1024,np.float64);sum_x2=0.
    sum_z={name:np.zeros(max(KS),np.float64) for name in paths}
    zz={name:np.zeros((max(KS),max(KS)),np.float64) for name in paths}
    cross={name:np.zeros((max(KS),max(KS)),np.float64) for name in ('old','t05')}
    for start in range(0,n,8192):
        end=min(start+8192,n)
        chunk=np.asarray(x[pos[start:end]],np.float32).astype(np.float64)
        assert np.isfinite(chunk).all()
        sum_x+=chunk.sum(0)
        sum_x2+=float(np.sum(chunk*chunk))
        proj={name:chunk@basis for name,basis in q.items()}
        for name,z in proj.items():
            sum_z[name]+=z.sum(0)
            zz[name]+=z.T@z
        for name in cross:cross[name]+=proj['new'].T@proj[name]
        if start//8192%20==0:print('compared',end,'/',n,flush=True)
    total=(sum_x2-float(sum_x@sum_x)/n)/n
    assert total>0
    answer={}
    for k in KS:
        item=dict(coverage={},overlap={})
        for name in paths:
            cov=zz[name][:k,:k]-np.outer(sum_z[name][:k],sum_z[name][:k])/n
            item['coverage'][name]=float(np.trace(cov)/n/total)
        for name in cross:
            ca=zz['new'][:k,:k]-np.outer(sum_z['new'][:k],sum_z['new'][:k])/n
            cb=zz[name][:k,:k]-np.outer(sum_z[name][:k],sum_z[name][:k])/n
            cc=cross[name][:k,:k]-np.outer(sum_z['new'][:k],sum_z[name][:k])/n
            cos=rank_cos(ca,cb,cc)
            item['overlap'][f'new_vs_{name}']=dict(mean_squared_cosine=float(np.mean(cos*cos)),
                median_angle_deg=float(np.median(np.rad2deg(np.arccos(cos)))),
                worst_angle_deg=float(np.max(np.rad2deg(np.arccos(cos)))))
        answer[str(k)]=item
    report=dict(complete=True,matched_rows=n,reported_K=reported,
        centered_native_total_variance=total,by_K=answer,
        inputs={str(p):sha(p) for p in (SPEC,Path(__file__),NEW/'iso/complete.json',
            NEW/'prepared.json',OLD/'complete.json',T05/'complete.json')},
        scope='Same-photo descriptive span comparison; not landscape semantic certification')
    (OUT/'complete.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:report[k] for k in ('matched_rows','reported_K','by_K')},indent=2))


if __name__=='__main__':
    assert len(sys.argv)==2 and sys.argv[1] in ('battery','run')
    {'battery':battery,'run':main}[sys.argv[1]]()
