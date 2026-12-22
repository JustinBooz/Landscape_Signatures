#!/usr/bin/env python3
"""Score newly fitted F3-L maps on a common panel, preserving each peer space."""
import argparse,hashlib,json,os,sys
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[2];GP=ROOT/'graph_pipeline'
sys.path.insert(0,str(GP))
from interrogation import io as I
BASE=Path(os.environ.get('F3_LANDSCAPE_BASE', GP/'outputs_v2_vitl_iso/f3_landscape_anchor_20260924'))
PANEL=GP/'outputs_v2_vitl_iso/common_axis_panel_20260924'
TUNNEL=GP/'outputs_v2_vitl_tunnel_filtered_20260924'
def anchor_path(arm):
    return TUNNEL/f'{arm}_embeddings_normed.mmap' if arm in ['iso','lo'] else GP/'outputs_v2_vitl_rec/embeddings_normed.mmap'
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()
def identity(p):
    p=Path(p);s=p.stat();return dict(path=str(p.resolve()),bytes=s.st_size,mtime_ns=s.st_mtime_ns)
def scores(x,mu,basis):
    good=np.isfinite(x).all(1)&(np.linalg.norm(x,axis=1)>0)
    out=np.full((len(x),basis.shape[1]),np.nan,dtype=np.float32)
    out[good]=(x[good]-mu)@basis
    return out
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--arm',choices=['iso','rec','lo'],required=True);a=ap.parse_args()
    x=np.array([[1.,2.],[3.,4.],[0.,0.],[np.nan,2.]])
    s=scores(x,np.array([1.,1.]),np.array([[0.,2.],[1.,0.]]))
    assert np.array_equal(s[:2],[[1,0],[3,4]]) and np.isnan(s[2:]).all()
    d=BASE/a.arm;r=json.loads((d/'complete.json').read_text());assert r['complete'] and r['prepared_sha256']==sha(BASE/'prepared.json')
    for n,h in r['products'].items():assert sha(d/n)==h
    prepared=json.loads((BASE/'prepared.json').read_text())
    for p,h in prepared['inputs'].items():assert sha(p)==h
    for p,ident in prepared['large_inputs'].items():assert identity(p)==ident
    pr=json.loads((PANEL/'complete.json').read_text());assert sha(PANEL/'pool.parquet')==pr['products']['pool.parquet']
    pool=pd.read_parquet(PANEL/'pool.parquet');assert pool.image_uid.is_unique
    align_path=GP/'outputs_v2_7b/cross_variant_alignment.parquet'
    al=pd.read_parquet(align_path,columns=['image_uid','confident','global_index_7b_v2','global_index_aim_v2','global_index_vjepa2_v2'])
    al=al[al.confident&al.image_uid.isin(pool.image_uid)]
    assert al.image_uid.is_unique
    joined=pool.merge(al,on='image_uid',how='left',validate='one_to_one',sort=False)
    assert joined.image_uid.equals(pool.image_uid)
    present=joined.global_index_7b_v2.notna().to_numpy()
    assert np.array_equal(joined.loc[present,'global_index_7b_v2'].to_numpy(),joined.loc[present,'native_7b_row'].to_numpy())
    out=d/'common_panel';out.mkdir(exist_ok=True)
    products={};observed={};arrays={}
    for view in [a.arm,'aim_v2','vjepa2_v2']:
        with np.load(d/f'{view}_axes.npz') as z:mu=z['mean'];basis=z['basis']
        if view==a.arm:
            path=anchor_path(view);dim=1024
            assert path.stat().st_size%(dim*2)==0
            mm=np.memmap(path,mode='r',dtype=np.float16,shape=(path.stat().st_size//(dim*2),dim));rows=joined.native_7b_row.to_numpy(np.int64);valid=np.ones(len(pool),bool)
        else:
            mm=I.embeddings_mmap(view);valid=present.copy();rows=joined[f'global_index_{view}'].fillna(-1).to_numpy(np.int64)
        before=identity(mm.filename);ss=np.full((len(pool),basis.shape[1]),np.nan,np.float32)
        idx=np.flatnonzero(valid)
        for start in range(0,len(idx),1024):
            ii=idx[start:start+1024];assert (rows[ii]>=0).all() and (rows[ii]<len(mm)).all()
            ss[ii]=scores(np.asarray(mm[rows[ii]],np.float32),mu,basis)
        assert before==identity(mm.filename)
        np.save(out/f'{view}.npy',ss);products[f'{view}.npy']=sha(out/f'{view}.npy');observed[view]=int(np.isfinite(ss).all(1).sum());arrays[view]=ss
    common=np.logical_and.reduce([np.isfinite(ss).all(1) for ss in arrays.values()]);joined['all_views_observed']=common
    discovery=pd.read_parquet(BASE/'alignment.parquet',columns=['image_uid']);eligible=np.load(BASE/'eligible.npy')
    joined['in_discovery_population']=joined.image_uid.isin(discovery.loc[eligible,'image_uid'])
    if 'night_threshold' in prepared:
        context=GP/'outputs_v2_vitl_iso/f3_landscape_anchor_20260924/semantic_counterexamples/corpus_context'
        ctx=json.loads((context/'complete.json').read_text())
        assert ctx['complete'] and sha(context/'scores.npy')==ctx['scores_sha256']
        exposure=np.load(context/'scores.npy',mmap_mode='r')[joined.native_7b_row.to_numpy(np.int64),:2]
        joined['landscape_fit_eligible']=np.isfinite(exposure).all(1)&(exposure[:,0]<prepared['threshold'])&(exposure[:,1]<prepared['night_threshold'])
        assert joined.landscape_fit_eligible.dtype==bool
    joined.to_parquet(out/'pool.parquet',index=False);products['pool.parquet']=sha(out/'pool.parquet')
    result=dict(complete=True,arm=a.arm,rows=len(pool),observed=observed,all_views_observed=int(common.sum()),discovery_overlap=int(joined.in_discovery_population.sum()),products=products,fit_receipt_sha256=sha(d/'complete.json'),script_sha256=sha(__file__),scope='Retrospective common caption panel, with explicit discovery overlap. Native per-view coordinates; peers unfiltered. Scores are not validated names or nuisance probabilities.')
    (out/'complete.tmp.json').write_text(json.dumps(result,indent=2)+'\n');(out/'complete.tmp.json').replace(out/'complete.json')
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
