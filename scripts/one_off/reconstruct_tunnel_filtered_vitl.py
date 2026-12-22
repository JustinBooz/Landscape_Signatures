#!/usr/bin/env python3
"""Resumable full-corpus ViT-L reconstruction excluding supported tunnel atoms."""
import argparse, hashlib, json, os
from pathlib import Path
import numpy as np
import pandas as pd
import scipy.sparse as sp
from isolated_signal_reconstruction import load_decoder

ROOT=Path(__file__).resolve().parents[2];GP=ROOT/'graph_pipeline'
SEP=GP/'outputs_v2_7b/landscape_content_separation_20260923'
POOL=SEP/'pooled_region_responses/parts'
ATOMS=SEP/'evidence_synthesis/atoms.parquet'
FLAGS=GP/'outputs_v2_vitl_iso/f3_landscape_anchor_20260924/semantic_counterexamples/atoms.parquet'
PARAMS=GP/'outputs_v2_vitl/region_sae/lattice8_vitl_m32768_k64_s0_conv/params.pt'
SPEC=ROOT/'v2/tunnel_atom_filter_amendment_20260924.md'
OUT=GP/'outputs_v2_vitl_tunnel_filtered_20260924'
N,D,M=16576564,1024,32768

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()
def write_json(p,x):
    q=p.with_suffix('.tmp.json');q.write_text(json.dumps(x,indent=2)+'\n');q.replace(p)
def read_masks():
    a=pd.read_parquet(ATOMS,columns=['atom','tier']).sort_values('atom')
    f=pd.read_parquet(FLAGS,columns=['atom','tunnel_both_same_route']).sort_values('atom')
    assert len(a)==len(f)==M and np.array_equal(a.atom.to_numpy(),np.arange(M)) and np.array_equal(f.atom.to_numpy(),a.atom.to_numpy())
    t=a.tier.to_numpy();flag=f.tunnel_both_same_route.to_numpy(bool)
    iso=(~np.isin(t,['capture-consistent','mixed']))&~flag
    lo=(t=='landscape-consistent')&~flag
    assert int(flag.sum())==293 and int(((t=='landscape-consistent')&flag).sum())==138
    assert int(((~np.isin(t,['capture-consistent','mixed']))&flag).sum())==233
    return iso,lo
def compute(ip,ix,data,obs,W,b,iso,lo):
    n=len(ip)-1
    assert len(obs)==n and ip[0]==0 and ip[-1]==len(ix)==len(data)
    assert np.isfinite(data).all() and (data>=0).all() and ((ix>=0)&(ix<M)).all()
    X=sp.csr_matrix((data.astype(np.float32),ix.astype(np.int64),ip.astype(np.int64)),shape=(n,M))
    out={}
    for name,keep in [('iso',iso),('lo',lo)]:
        y=np.asarray(X[:,keep]@W[keep],np.float32)+b
        y[~obs]=0
        norm=np.linalg.norm(y,axis=1)
        y/=np.maximum(norm,1e-12)[:,None]
        y[norm==0]=0
        assert np.isfinite(y).all()
        out[name]=y.astype(np.float16)
    return out
def battery():
    W=np.zeros((M,2),np.float32);W[0]=[1,0];W[1]=[0,1]
    b=np.zeros(2,np.float32);ip=np.array([0,2,3,3]);ix=np.array([0,1,1]);d=np.ones(3,np.float32);obs=np.array([1,1,0],bool)
    iso=np.zeros(M,bool);iso[0]=True;lo=iso.copy()
    # The production shape is 1024; the arithmetic accepts this 2-D fixture.
    x=compute(ip,ix,d,obs,W,b,iso,lo)
    assert np.allclose(x['iso'][0],[1,0]) and np.allclose(x['iso'][1],[0,0]) and np.allclose(x['iso'][2],[0,0])
    return {'flagged_atom_removed':'pass','unobserved_zero':'pass','observed_zero':'pass'}
def main():
    battery();iso,lo=read_masks();parts=sorted(POOL.glob('*.means.npz'));assert len(parts)==2028
    OUT.mkdir(parents=True,exist_ok=True);(OUT/'parts').mkdir(exist_ok=True)
    contract=dict(n=N,d=D,parts=len(parts),keep_iso=int(iso.sum()),keep_lo=int(lo.sum()),
        inputs={str(p):sha(p) for p in [ATOMS,FLAGS,PARAMS,SPEC,Path(__file__),SEP/'pooled_region_responses/contract.json']})
    cp=OUT/'contract.json'
    if cp.exists():assert json.loads(cp.read_text())==contract,'Changed generation contract'
    else:write_json(cp,contract)
    paths={name:OUT/f'{name}_embeddings_normed.mmap' for name in ['iso','lo']}
    maps={}
    for name,p in paths.items():
        if not p.exists():
            maps[name]=np.memmap(p,dtype=np.float16,mode='w+',shape=(N,D));maps[name].flush()
        else:
            assert p.stat().st_size==N*D*2
            maps[name]=np.memmap(p,dtype=np.float16,mode='r+',shape=(N,D))
    W,b=load_decoder(PARAMS);assert W.shape==(M,D) and b.shape==(D,)
    covered=np.zeros(N,bool);zeros={k:0 for k in maps}
    for j,p in enumerate(parts,1):
        receipt=OUT/'parts'/f'{p.name}.json';up=p.with_name(p.name.replace('.means.npz','.done.json'))
        uj=json.loads(up.read_text());assert uj['output']['sha256']==sha(p),'Pooled source hash mismatch'
        with np.load(p,allow_pickle=False) as z:
            gi=z['global_index'].astype(np.int64);ip=z['indptr'];ix=z['indices'];data=z['data'];obs=z['response_observed'].astype(bool)
        assert len(gi)>0 and np.array_equal(gi,np.arange(gi[0],gi[0]+len(gi))) and gi[0]>=0 and gi[-1]<N
        assert not covered[gi].any();covered[gi]=True
        ident=dict(source_sha256=uj['output']['sha256'],contract_sha256=sha(cp),row0=int(gi[0]),rows=len(gi))
        if receipt.exists():
            r=json.loads(receipt.read_text());assert all(r[k]==v for k,v in ident.items())
            for name,mm in maps.items():assert sha_bytes(mm[gi])==r[f'{name}_sha256']
        else:
            out=compute(ip,ix,data,obs,W,b,iso,lo)
            r=ident.copy()
            for name,mm in maps.items():
                mm[gi]=out[name];mm.flush();r[f'{name}_sha256']=sha_bytes(out[name])
            write_json(receipt,r)
        for name,mm in maps.items():zeros[name]+=int(np.count_nonzero(~np.any(mm[gi]!=0,axis=1)))
        if j%50==0:print('Tunnel-filtered reconstruction',j,'/',len(parts),flush=True)
    assert covered.all()
    # Independent fixed-spread re-derivation from pooled responses.
    pick=np.linspace(0,N-1,257,dtype=np.int64);checked=[]
    for p in parts:
        with np.load(p,allow_pickle=False) as z:
            gi=z['global_index'];sel=pick[(pick>=gi[0])&(pick<=gi[-1])]
            if not len(sel):continue
            ip=z['indptr'];ix=z['indices'];data=z['data'];obs=z['response_observed']
            loc=sel-gi[0];subip=np.r_[0,np.cumsum(np.diff(ip)[loc])]
            subix=np.concatenate([ix[ip[k]:ip[k+1]] for k in loc]);subdata=np.concatenate([data[ip[k]:ip[k+1]] for k in loc])
            x=compute(subip,subix,subdata,obs[loc],W,b,iso,lo)
            for name in maps:assert np.array_equal(x[name],maps[name][sel]),(name,p)
            checked.extend(sel.tolist())
    assert np.array_equal(np.sort(checked),pick)
    write_json(OUT/'complete.json',dict(complete=True,contract_sha256=sha(cp),rows=N,parts=len(parts),zeros=zeros,
        sampled_exact=257,paths={k:str(v) for k,v in paths.items()},scope='Tunnel evidence removed from primary and landscape-only vectors; full reconstruction unchanged.'))
    print('Tunnel-filtered full corpus complete',N,flush=True)
def sha_bytes(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--check',action='store_true');a=ap.parse_args()
    print(json.dumps(battery())) if a.check else main()
