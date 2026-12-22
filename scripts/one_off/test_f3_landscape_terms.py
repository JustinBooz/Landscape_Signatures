#!/usr/bin/env python3
"""Controlled vocabulary leakage and pole-orientation test, no real labels."""
import contextlib,io,json,sys,tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import f3_landscape_terms as M
def dump(p,d):p.write_text(json.dumps(d))
def main():
    original=M.BASE,M.C,sys.argv
    try:
        with tempfile.TemporaryDirectory() as td:
            base=Path(td);M.BASE=base/'new';M.C=base/'captions';src=M.BASE/'iso/common_panel';src.mkdir(parents=True);M.C.mkdir()
            n=7000;z=np.tile(np.linspace(-1,1,1000),7);uids=[f'u{i:05}' for i in range(n)]
            pool=pd.DataFrame(dict(image_uid=uids,fold=[0]*1000+[2]*6000,scene_weight=np.ones(n)))
            pool.to_parquet(src/'pool.parquet',index=False);np.save(src/'iso.npy',np.column_stack([z,-z]).astype(np.float32))
            dump(src/'complete.json',dict(complete=True,products={p.name:M.sha(p) for p in src.iterdir()}))
            captions=pd.DataFrame([dict(image_uid=uids[i],model='fixture',terms=(['rock'] if z[i]>0 else ['building'])+(['test_only'] if i>=1000 else [])) for i in range(n)])
            captions.to_parquet(M.C/'caption_terms_cache.parquet',index=False);dump(M.C/'complete.json',dict(product_sha256=M.sha(M.C/'caption_terms_cache.parquet')))
            sys.argv=['fixture','--arm','iso']
            with contextlib.redirect_stdout(io.StringIO()):M.main()
            out=src/'measured_terms';r=json.loads((out/'complete.json').read_text())
            a,b=r['axes'];assert a['positive_terms']==['rock'] and a['negative_terms']==['building'];assert b['positive_terms']==['building'] and b['negative_terms']==['rock']
            df=pd.read_parquet(out/'associations.parquet');assert set(df.term)=={'rock','building'} and np.allclose(abs(df.difference),1)
            assert r['models']['fixture']=={'train_captions':1000,'test_captions':6000,'vocabulary':2}
            # A changed caption generation must be refused, not silently ingested.
            before=M.sha(out/'associations.parquet');captions.iloc[:100].to_parquet(M.C/'caption_terms_cache.parquet',index=False)
            try:M.main()
            except AssertionError:pass
            else:raise AssertionError('Accepted stale caption generation')
            assert before==M.sha(out/'associations.parquet')
            result=dict(training_only_vocabulary='pass',reversed_axis_poles='pass',known_rate_difference='pass',caption_support_counts='pass',stale_caption_refusal='pass',script_sha256=M.sha(M.__file__),test_sha256=M.sha(__file__))
    finally:M.BASE,M.C,sys.argv=original
    target=M.ROOT/'v2/review_2026-09-24/f3_landscape_term_adapter_checks.json';target.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
if __name__=='__main__':main()
