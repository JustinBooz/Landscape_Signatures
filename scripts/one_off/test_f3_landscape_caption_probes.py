#!/usr/bin/env python3
"""End-to-end controlled fixture for paired rows and invalid-input refusal."""
import contextlib,io,json,sys,tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import f3_landscape_caption_probes as M

def dump(p,d):p.write_text(json.dumps(d))

def main():
    original=(M.BASE,M.P,M.C,sys.argv)
    try:
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);M.BASE=root/'new';M.P=root/'old';M.C=root/'captions'
            src=M.BASE/'iso/common_panel'
            for p in [src,M.P,M.C]:p.mkdir(parents=True)
            n=120;ids=[f'u{i:03}' for i in range(n)];y=np.arange(n)%2
            values=np.column_stack([y,np.sin(np.arange(n))]).astype(np.float32)
            pool=pd.DataFrame(dict(image_uid=ids,fold=[0]*10+[2]*110,scene_weight=np.linspace(.5,1,n),source=['source']*n,all_views_observed=np.arange(n)!=10,in_discovery_population=np.arange(n)>=60))
            pool.to_parquet(src/'pool.parquet',index=False);pool.to_parquet(M.P/'pool.parquet',index=False)
            for v in ['iso','aim_v2','vjepa2_v2']:np.save(src/f'{v}.npy',values)
            np.save(M.P/'F3.npy',values)
            dump(M.P/'complete.json',dict(products={'F3.npy':M.sha(M.P/'F3.npy')}))
            dump(M.BASE/'iso/complete.json',dict(complete=True))
            products={p.name:M.sha(p) for p in src.iterdir()}
            dump(src/'complete.json',dict(complete=True,fit_receipt_sha256=M.sha(M.BASE/'iso/complete.json'),products=products))
            captions=pd.DataFrame([dict(image_uid=ids[i],model='fixture',terms=[] if i==11 else ['dashboard'] if y[i] else ['forest']) for i in range(n) if i!=12])
            captions.to_parquet(M.C/'caption_terms_cache.parquet',index=False)
            dump(M.C/'complete.json',dict(product_sha256=M.sha(M.C/'caption_terms_cache.parquet')))
            sys.argv=['fixture','--arm','iso']
            with contextlib.redirect_stdout(io.StringIO()):M.main()
            report=json.loads((src/'caption_probes/complete.json').read_text())
            assert report['coverage']['fixture']=={'rows':107,'discovery_overlap':60},report
            d=pd.read_parquet(src/'caption_probes/associations.parquet')
            assert d.n.eq(107).all()
            probe=d[(d.axis_0based==0)&(d.term=='dashboard')]
            assert probe.supported.all() and np.allclose(probe.correlation,1)
            assert d[d.term=='glare'].correlation.isna().all()
            # Stale input must fail before previously generated diagnostics are replaced.
            old_hash=M.sha(src/'caption_probes/associations.parquet')
            np.save(src/'aim_v2.npy',values+1)
            try:M.main()
            except AssertionError:pass
            else:raise AssertionError('Stale score array was accepted')
            assert M.sha(src/'caption_probes/associations.parquet')==old_hash
            result=dict(paired_rows=107,discovery_overlap=60,empty_missing_and_unobserved_exclusions='pass',planted_correlation_all_views_modes='pass',unsupported_terms_missing='pass',stale_score_refusal='pass',producer_sha256=M.sha(M.__file__),test_sha256=M.sha(__file__))
    finally:M.BASE,M.P,M.C,sys.argv=original
    target=M.ROOT/'v2/review_2026-09-24/f3_landscape_caption_adapter_checks.json';target.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
if __name__=='__main__':main()
