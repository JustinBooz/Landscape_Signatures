#!/usr/bin/env python3
"""Freeze measured terms from retained-only views under exact parent UIDs."""
import json
from pathlib import Path
import pandas as pd
import prepare_exterior_v1_captions as P
from s30_refusal_readout import classify

def main():
    out=P.OUT/'parent_terms';out.mkdir(exist_ok=True)
    target=out/'caption_terms_cache.parquet';receipt=out/'complete.json'
    if receipt.exists():
        old=json.loads(receipt.read_text())
        for p,h in old['inputs'].items():assert P.M.sha(p)==h
        assert P.M.sha(target)==old['sha256'];print('parent caption terms checkpoint verified');return
    assert (P.OUT/'TARGETED_CAPTIONS_DONE.marker').exists()
    d=json.loads((P.OUT/'prepared.json').read_text());assert d['complete']
    for p,h in d['products'].items():assert P.M.sha(p)==h
    views=pd.read_parquet(P.OUT/'sample.parquet')
    terms=pd.read_parquet(P.OUT/'caption_terms_cache.parquet')
    valid={};paths=[P.OUT/'prepared.json',P.OUT/'sample.parquet',P.OUT/'caption_terms_cache.parquet',P.SPEC,Path(__file__)]
    for fam in terms.model.unique():
        path=P.OUT/'captions'/f'arm-empty_{fam}.jsonl';paths.append(path)
        with path.open() as f:
            for line in f:
                r=json.loads(line)
                if r.get('type')=='caption':valid[(r['image_uid'],fam)]=classify(r.get('text','')) not in ('degenerate','unreadable','refusal_prose')
    terms=terms[[valid.get((u,m),False) for u,m in zip(terms.image_uid,terms.model)]].copy()
    joined=terms.merge(views[['image_uid','parent_uid','global_index','retained_rectangle_cells','unchanged']],on='image_uid',validate='many_to_one')
    assert len(joined)==len(terms) and not joined[['parent_uid','model']].duplicated().any()
    joined=joined.rename(columns={'image_uid':'crop_uid','parent_uid':'image_uid'})
    joined.to_parquet(target,index=False)
    P.M.save(receipt,dict(complete=True,rows=len(joined),parent_images=int(joined.image_uid.nunique()),by_model={k:int(v) for k,v in joined.groupby('model').size().items()},
        inputs={str(p):P.M.sha(p) for p in paths},sha256=P.M.sha(target),scope='Largest retained-only rectangle per available main-panel parent; measured terms, incomplete selected coverage; changed views initially Gemma4 only'))
    print('parent caption terms ready',len(joined),flush=True)
if __name__=='__main__':main()
