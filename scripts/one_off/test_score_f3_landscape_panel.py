#!/usr/bin/env python3
"""End-to-end scorer fixture with permuted peer rows and missing representations."""
import contextlib,io,json,sys,tempfile
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
import score_f3_landscape_panel as M
def dump(p,d):p.write_text(json.dumps(d))
def main():
    original=M.GP,M.BASE,M.PANEL,M.TUNNEL,M.I,sys.argv
    try:
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);M.GP=root;M.BASE=root/'fit';M.PANEL=root/'old';M.TUNNEL=root/'filtered';d=M.BASE/'iso'
            for p in [d,M.PANEL,root/'outputs_v2_7b',M.TUNNEL]:p.mkdir(parents=True,exist_ok=True)
            n=20;uids=[f'u{i}' for i in range(n)];pool=pd.DataFrame(dict(image_uid=uids,native_7b_row=np.arange(n),fold=[2]*n,scene_weight=np.ones(n),source=['fixture']*n))
            pool.to_parquet(M.PANEL/'pool.parquet',index=False);dump(M.PANEL/'complete.json',dict(products={'pool.parquet':M.sha(M.PANEL/'pool.parquet')}))
            p1=np.arange(n)[::-1];p2=np.roll(np.arange(n),3)
            align=pd.DataFrame(dict(image_uid=uids,confident=True,global_index_7b_v2=np.arange(n),global_index_aim_v2=p1,global_index_vjepa2_v2=p2))
            align.iloc[:-1].to_parquet(root/'outputs_v2_7b/cross_variant_alignment.parquet',index=False)
            align[['image_uid']].to_parquet(M.BASE/'alignment.parquet',index=False);np.save(M.BASE/'eligible.npy',np.arange(n)!=1)
            arrays={};maps={}
            for v,dim,perm in [('iso',1024,np.arange(n)),('aim_v2',3,p1),('vjepa2_v2',2,p2)]:
                x=np.zeros((n,dim),np.float16);x[perm,0]=np.arange(n)+1;x[perm,1]=2*(np.arange(n)+1)
                if v=='iso':x[1]=0
                path=M.TUNNEL/'iso_embeddings_normed.mmap' if v=='iso' else root/f'{v}.mmap'
                mm=np.memmap(path,mode='w+',dtype=np.float16,shape=x.shape);mm[:]=x;mm.flush();arrays[v]=x;maps[v]=np.memmap(path,mode='r',dtype=np.float16,shape=x.shape)
                basis=np.zeros((dim,2));basis[0,0]=1;basis[1,1]=-1;np.savez(d/f'{v}_axes.npz',basis=basis,mean=np.ones(dim))
            M.I=SimpleNamespace(embeddings_mmap=lambda v:maps[v])
            dump(M.BASE/'prepared.json',dict(inputs={},large_inputs={}))
            dump(d/'complete.json',dict(complete=True,prepared_sha256=M.sha(M.BASE/'prepared.json'),products={p.name:M.sha(p) for p in d.glob('*.npz')}))
            sys.argv=['fixture','--arm','iso']
            with contextlib.redirect_stdout(io.StringIO()):M.main()
            out=d/'common_panel';r=json.loads((out/'complete.json').read_text());assert r['all_views_observed']==18 and r['discovery_overlap']==19
            for v in ['aim_v2','vjepa2_v2']:
                s=np.load(out/f'{v}.npy');assert np.allclose(s[:-1,0],np.arange(n-1));assert np.allclose(s[:-1,1],-(2*(np.arange(n-1)+1)-1));assert np.isnan(s[-1]).all()
            assert np.isnan(np.load(out/'iso.npy')[1]).all()
            # Confident UID with conflicting anchor row must be refused.
            bad=align.iloc[:-1].copy();bad.loc[0,'global_index_7b_v2']=3;bad.to_parquet(root/'outputs_v2_7b/cross_variant_alignment.parquet',index=False)
            before=M.sha(out/'complete.json')
            try:M.main()
            except AssertionError:pass
            else:raise AssertionError('Conflicting UID/anchor row accepted')
            assert before==M.sha(out/'complete.json')
            result=dict(permuted_peer_rows='pass',per_view_mean_and_basis='pass',missing_peer_nan='pass',zero_vector_nan='pass',joint_coverage_and_discovery_overlap='pass',conflicting_anchor_row_refusal='pass',producer_sha256=M.sha(M.__file__),test_sha256=M.sha(__file__))
    finally:M.GP,M.BASE,M.PANEL,M.TUNNEL,M.I,sys.argv=original
    target=M.ROOT/'v2/review_2026-09-24/f3_landscape_score_adapter_checks.json';target.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
if __name__=='__main__':main()
