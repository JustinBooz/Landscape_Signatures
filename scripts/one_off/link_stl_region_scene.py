#!/usr/bin/env python
"""Focused frozen-dictionary correspondence; v2/stl_region_scene_link_prereg.md."""
import argparse
import json
from pathlib import Path
import sys
import time
import numpy as np
import pandas as pd
from scipy import sparse

REPO=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(REPO/'graph_pipeline'))
import stl_visual_features as S
from explanatory_axes import cli as A
ROOT=REPO/'graph_pipeline/outputs_v2_7b/stl_visual_features_20260923'
OUT=ROOT/'region_scene_link'
SPEC=REPO/'v2/stl_region_scene_link_prereg.md'


def clean(x):
    if isinstance(x,dict):return {str(k):clean(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [clean(v) for v in x]
    if isinstance(x,np.generic):return clean(x.item())
    if isinstance(x,float) and not np.isfinite(x):return None
    return x
def js(p,v):A.atomic_json(p,clean(v))
def identity():return {str(p):A.identity(p) for p in [Path(__file__),Path(S.__file__),SPEC]}


def correlation(x,y,min_firing=0):
    x=sparse.csr_matrix(x,dtype=np.float64);y=sparse.csr_matrix(y,dtype=np.float64)
    S.require(x.shape[0]==y.shape[0],'correlation row mismatch')
    n=x.shape[0]
    if n<10:return np.full((x.shape[1],y.shape[1]),np.nan)
    mx=np.asarray(x.mean(axis=0)).ravel();my=np.asarray(y.mean(axis=0)).ravel()
    vx=np.asarray(x.multiply(x).mean(axis=0)).ravel()-mx**2
    vy=np.asarray(y.multiply(y).mean(axis=0)).ravel()-my**2
    sx=np.sqrt(np.maximum(vx,0));sy=np.sqrt(np.maximum(vy,0))
    sx[sx<1e-10]=np.nan;sy[sy<1e-10]=np.nan
    if min_firing:
        sx[np.asarray((x>0).sum(axis=0)).ravel()<min_firing]=np.nan
        sy[np.asarray((y>0).sum(axis=0)).ravel()<min_firing]=np.nan
    cov=(x.T@y).toarray()/n-mx[:,None]*my[None,:]
    return np.clip(cov/(sx[:,None]*sy[None,:]),-1,1)


def select_partners(corr,k=3):
    out=[]
    for i,row in enumerate(corr):
        candidates=np.flatnonzero(np.isfinite(row)&(row>0))
        js_=candidates[np.argsort(-row[candidates],kind='stable')[:k]]
        out.extend((i,int(j),rank+1) for rank,j in enumerate(js_))
    return out


def battery():
    rng=np.random.default_rng(31);x=rng.random((100,4));y=rng.random((100,7));y[:,5]=x[:,2]
    c=correlation(x,y);ref=np.corrcoef(x.T,y.T)[:4,4:]
    S.require(np.allclose(c,ref,atol=1e-12),'sparse/dense correlation')
    S.require(np.allclose(c,correlation(2*x+3,4*y-2),atol=1e-12),'correlation scale/offset')
    z=np.column_stack([y,np.ones(100)])
    S.require(np.isnan(correlation(x,z)[:,-1]).all(),'constant atom scored')
    pairs=select_partners(c,1);S.require(dict((i,j) for i,j,_ in pairs)[2]==5,'permuted planted partner')
    frozen=list(pairs);test_cor=correlation(x,np.flip(y,axis=0))
    S.require(frozen==pairs and test_cor[2,5]<.5,'fixed partner evaluated under changed later data')
    sparse_x=sparse.csr_matrix(np.where(x>.7,x,0));sparse_y=sparse.csr_matrix(np.where(y>.7,y,0))
    S.require(np.allclose(correlation(sparse_x,sparse_y),np.corrcoef(sparse_x.toarray().T,sparse_y.toarray().T)[:4,4:],atol=1e-12),'sparse zeros')
    js(OUT/'certificate.json',{'verdict':'PASS','checks':6,'identity':identity()});print('Link battery PASS 6',flush=True)


def run():
    cert=json.loads((OUT/'certificate.json').read_text());S.require(cert['identity']==identity(),'stale link certificate')
    for stage in ('prepare','score','analyze'):
        r=json.loads((ROOT/(stage+'.done.json')).read_text())
        for p,i in r['products'].items():S.require(A.identity(p)==i,'upstream product changed')
    inputs={str(ROOT/f):A.identity(ROOT/f) for f in ('prepare.done.json','score.done.json','analyze.done.json','pool.parquet','evidence.parquet','scene_codes.npz','region_codes.npz')}
    key=A.digest({'code':identity(),'inputs':inputs});done=OUT/'done.json'
    if done.exists():
        d=json.loads(done.read_text());S.require(d['key']==key,'stale link inputs')
        for p,i in d['products'].items():S.require(A.identity(p)==i,'changed link product')
        print('Verified existing focused links');return
    t=time.perf_counter();m=pd.read_parquet(ROOT/'pool.parquet');e=pd.read_parquet(ROOT/'evidence.parquet')
    atoms=np.sort(e.loc[e.family=='region_atom','axis_or_atom_index'].unique())
    region=sparse.load_npz(ROOT/'region_codes.npz')[:,atoms];scene=sparse.load_npz(ROOT/'scene_codes.npz')
    # Collapse mixed-type places once for cross-feature correspondence.
    places=m.copy();places['stl_type']=0;features=sparse.hstack([region,scene],format='csr')
    def means(mask):return S.place_means(places,features,mask)
    c,v=means(m.spatial_discovery.to_numpy(bool));R=len(atoms)
    corr=correlation(v[:,:R],v[:,R:],min_firing=10)
    pairs=select_partners(corr);partner_ids=np.sort(np.unique([j for _,j,_ in pairs]));partner_pos={j:i for i,j in enumerate(partner_ids)}
    js(OUT/'selection.json',{'selection':'spatial discovery only','region_atoms':atoms.tolist(),'partners':[{'region_atom':int(atoms[i]),'scene_atom':j,'rank':rank,'discovery_r':float(corr[i,j])} for i,j,rank in pairs]})
    values={};support={}
    compact=sparse.hstack([region,scene[:,partner_ids]],format='csr')
    for arm in ('spatial','strict'):
        for split in ('discovery','validation','test'):
            mask=m[arm+'_'+split].to_numpy(bool);cells,cv=S.place_means(places,compact,mask)
            values[arm+'_'+split]=correlation(cv[:,:R],cv[:,R:]);support[arm+'_'+split]=len(cells)
    rows=[]
    for i,j,rank in pairs:
        row={'region_config':'lattice8_vitl_m32768_k64_s0_conv','region_epoch':149,'region_atom':int(atoms[i]),'scene_tag':'native4096conv','scene_seed':0,'scene_epoch':145,'scene_atom':j,'rank':rank}
        for name,c_ in values.items():row[name+'_r']=c_[i,partner_pos[j]];row[name+'_n_places']=support[name]
        rows.append(row)
    strata=[]
    for arm in ('spatial','strict'):
        later=(m[arm+'_validation']|m[arm+'_test']).to_numpy(bool)
        for source in sorted(m.loc[later,'source'].unique()):
            mask=later&(m.source.to_numpy()==source);cells,cv=S.place_means(places,compact,mask)
            c_=correlation(cv[:,:R],cv[:,R:])
            for i,j,rank in pairs:
                r=c_[i,partner_pos[j]]
                if np.isfinite(r):strata.append({'arm':arm,'source':source,'region_atom':int(atoms[i]),'scene_atom':j,'r':r,'n_places':len(cells)})
    result=pd.DataFrame(rows);ss=pd.DataFrame(strata)
    for file,df in [('links.parquet',result),('source_correlations.parquet',ss)]:
        path=OUT/file;tmp=path.with_suffix('.tmp');df.to_parquet(tmp,index=False);tmp.replace(path)
    elapsed=time.perf_counter()-t
    summary={'n_images':len(m),'n_region_atoms':len(atoms),'n_scene_atoms_searched':scene.shape[1],'n_selected_links':len(result),'compute_wall_seconds':elapsed,'scope':'retrospective descriptive correspondence; spatial-discovery selection, strict arm is a sensitivity of those selected links, not a separate capture-disjoint selection','median_discovery_r':result.spatial_discovery_r.median(),'median_spatial_test_r':result.spatial_test_r.median(),'median_strict_test_r':result.strict_test_r.median(),'source_checks':'separate per-source later-place correlations; no permutation significance or semantic equivalence claim'}
    js(OUT/'summary.json',summary)
    lines=['# Current ViT-L region to 7B scene links','',f"{len(atoms)} nominated region atoms searched against 32,768 scene atoms; {len(result)} positive discovery-selected links. Computation: {elapsed:.2f} seconds (excluding queue, certification and input hashing).",'',summary['scope'], '', 'No permutation significance, naming validation or proof of identical meaning follows. Native DINO reconstruction coverage is unchanged.','', '| Region atom | Scene atom | Discovery r | Validation r | Replication r | Strict replication r |','|---|---|---|---|---|---|']
    for r in result.itertuples():
        lines.append(f'| {r.region_atom} | {r.scene_atom} | {r.spatial_discovery_r:.3f} | {r.spatial_validation_r:.3f} | {r.spatial_test_r:.3f} | {r.strict_test_r:.3f} |')
    (OUT/'report.md').write_text('\n'.join(lines)+'\n')
    products={str(OUT/f):A.identity(OUT/f) for f in ('links.parquet','source_correlations.parquet','selection.json','summary.json','report.md')}
    js(done,{'key':key,'products':products});print(json.dumps(clean(summary)),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['battery','run']);args=ap.parse_args();OUT.mkdir(exist_ok=True)
    battery() if args.stage=='battery' else run()
